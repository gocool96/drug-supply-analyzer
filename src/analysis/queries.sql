-- ===========================================================================
-- Canadian Drug Supply & Safety Analyzer -- analytical query library
-- ===========================================================================
--
-- HOW THIS FILE IS PARSED
--   Every query is introduced by a header block of SQL line comments:
--
--     -- name:     machine key used by analysis.load_query()  (required)
--     -- question: the business question the query answers     (required)
--     -- technique: the SQL technique on show                  (optional)
--     -- param: <name> = <default>                             (optional, repeatable)
--
--   Everything from the header to the next "-- name:" line is the query body.
--   Parameters are ALWAYS bound (named ":param" style) -- nothing in this file
--   is ever built by string concatenation of user input.
--
-- DATA NOTES THAT DRIVE THE SQL BELOW
--   1. Dates are TEXT. Real DPD rows contain NULLs, empty strings and the odd
--      malformed value, so every date is guarded with a GLOB shape test before
--      it is fed to substr() or julianday().
--   2. Status strings are matched case-insensitively after TRIM(). The DPD
--      values seen in practice are MARKETED, APPROVED, DORMANT,
--      CANCELLED PRE MARKET and CANCELLED POST MARKET, but the exact set is
--      not guaranteed -- run the status_value_census query first and adjust
--      the "market exit" predicate if new values show up.
--   3. "Market exit" is defined once, consistently, as:
--          UPPER(TRIM(status)) LIKE 'CANCELLED%' OR UPPER(TRIM(status)) = 'DORMANT'
--      DORMANT is included because a dormant product is not being supplied,
--      even though its authorisation is still alive.
--   4. Company names are joined on UPPER(TRIM(name)) because dim_drug carries
--      a free-text company name while dim_company is keyed by company_code,
--      and the two are not linked by a foreign key in the source data.
-- ===========================================================================


-- name: status_value_census
-- question: Which product status values does the DPD actually use, how common
--           is each one, and over what date range do they appear?
-- technique: defensive aggregation -- run this BEFORE trusting any query that
--            filters on a literal status string.
SELECT
    UPPER(TRIM(COALESCE(fs.status, '(missing)')))  AS status_value,
    COUNT(*)                                       AS status_events,
    COUNT(DISTINCT fs.drug_code)                   AS distinct_products,
    MIN(NULLIF(TRIM(fs.history_date), ''))         AS first_seen,
    MAX(NULLIF(TRIM(fs.history_date), ''))         AS last_seen
FROM fact_status AS fs
GROUP BY status_value
ORDER BY status_events DESC, status_value;


-- name: summary_stats
-- question: What are the headline numbers for this database in one row?
-- technique: scalar subqueries -- returns exactly one row even on an empty
--            database, so the dashboard never has to special-case "no data".
SELECT
    (SELECT COUNT(*) FROM dim_drug)                                       AS total_products,
    (SELECT COUNT(*)
       FROM v_current_status
      WHERE UPPER(TRIM(COALESCE(status, ''))) = 'MARKETED')               AS marketed_products,
    (SELECT COUNT(*)
       FROM v_current_status
      WHERE UPPER(TRIM(COALESCE(status, ''))) LIKE 'CANCELLED%'
         OR UPPER(TRIM(COALESCE(status, ''))) = 'DORMANT')                AS exited_products,
    (SELECT COUNT(DISTINCT UPPER(TRIM(company_name)))
       FROM dim_drug
      WHERE NULLIF(TRIM(company_name), '') IS NOT NULL)                   AS distinct_companies,
    (SELECT COUNT(*) FROM dim_company)                                    AS registered_companies,
    (SELECT COUNT(DISTINCT UPPER(TRIM(ingredient_name)))
       FROM dim_active_ingredient
      WHERE NULLIF(TRIM(ingredient_name), '') IS NOT NULL)                AS distinct_ingredients,
    (SELECT COUNT(*) FROM fact_status)                                    AS status_events,
    (SELECT COUNT(*) FROM doc_recall)                                     AS total_recalls,
    (SELECT MIN(TRIM(history_date))
       FROM fact_status
      WHERE TRIM(COALESCE(history_date, ''))
            GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*')           AS first_status_date,
    (SELECT MAX(TRIM(history_date))
       FROM fact_status
      WHERE TRIM(COALESCE(history_date, ''))
            GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*')           AS last_status_date,
    (SELECT MIN(TRIM(start_date))
       FROM doc_recall
      WHERE TRIM(COALESCE(start_date, ''))
            GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*')           AS first_recall_date,
    (SELECT MAX(TRIM(start_date))
       FROM doc_recall
      WHERE TRIM(COALESCE(start_date, ''))
            GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*')           AS last_recall_date;


-- name: market_exit_trend
-- question: How many drug products left the Canadian market each year, and is
--           the trend getting worse or better year over year?
-- technique: CTE chain + LAG() to compare each year against the previous one.
-- note: a product that goes DORMANT in one year and CANCELLED in a later year
--       is counted once per year, which is the intended reading -- the metric
--       is "exit events per year", not "products that will never return".
WITH exit_event AS (
    SELECT
        fs.drug_code,
        substr(TRIM(fs.history_date), 1, 4) AS exit_year
    FROM fact_status AS fs
    WHERE TRIM(COALESCE(fs.history_date, ''))
          GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*'
      AND (
              UPPER(TRIM(COALESCE(fs.status, ''))) LIKE 'CANCELLED%'
           OR UPPER(TRIM(COALESCE(fs.status, ''))) = 'DORMANT'
          )
),
per_year AS (
    SELECT
        exit_year,
        COUNT(DISTINCT drug_code) AS products_exited
    FROM exit_event
    GROUP BY exit_year
),
with_previous AS (
    SELECT
        exit_year,
        products_exited,
        LAG(products_exited) OVER (ORDER BY exit_year) AS prev_year_exits
    FROM per_year
)
SELECT
    exit_year,
    products_exited,
    prev_year_exits,
    products_exited - prev_year_exits AS change_vs_prev_year,
    ROUND(
        100.0 * (products_exited - prev_year_exits) / NULLIF(prev_year_exits, 0),
        1
    ) AS pct_change_vs_prev_year
FROM with_previous
ORDER BY exit_year;


-- name: launches_by_year
-- question: How many new products entered the Canadian market each year, and
--           what does the cumulative and 3-year smoothed picture look like?
-- technique: CTE + two framed window functions (running total, moving average).
WITH launch AS (
    -- One launch date per product: the earliest non-blank original_market_date
    -- across all of that product's status rows.
    SELECT
        fs.drug_code,
        MIN(TRIM(fs.original_market_date)) AS market_date
    FROM fact_status AS fs
    WHERE TRIM(COALESCE(fs.original_market_date, ''))
          GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*'
    GROUP BY fs.drug_code
),
per_year AS (
    SELECT
        substr(market_date, 1, 4) AS launch_year,
        COUNT(*)                  AS products_launched
    FROM launch
    GROUP BY launch_year
)
SELECT
    launch_year,
    products_launched,
    SUM(products_launched) OVER (
        ORDER BY launch_year
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS cumulative_products,
    ROUND(
        AVG(products_launched) OVER (
            ORDER BY launch_year
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ),
        1
    ) AS moving_avg_3yr
FROM per_year
ORDER BY launch_year;


-- name: product_lifespan_by_class
-- question: How long does a product typically survive on the Canadian market
--           before it is cancelled or goes dormant, and does that differ by
--           therapeutic area?
-- technique: CTE chain, julianday() date arithmetic, and a median computed
--            with ROW_NUMBER()/COUNT() OVER (SQLite has no MEDIAN function).
WITH exit_event AS (
    SELECT
        fs.drug_code,
        MIN(TRIM(fs.history_date)) AS exit_date
    FROM fact_status AS fs
    WHERE TRIM(COALESCE(fs.history_date, ''))
          GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*'
      AND (
              UPPER(TRIM(COALESCE(fs.status, ''))) LIKE 'CANCELLED%'
           OR UPPER(TRIM(COALESCE(fs.status, ''))) = 'DORMANT'
          )
    GROUP BY fs.drug_code
),
launch AS (
    SELECT
        fs.drug_code,
        MIN(TRIM(fs.original_market_date)) AS market_date
    FROM fact_status AS fs
    WHERE TRIM(COALESCE(fs.original_market_date, ''))
          GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*'
    GROUP BY fs.drug_code
),
primary_atc AS (
    -- A product can carry several ATC rows. Take one, deterministically, so a
    -- multi-class product is not double counted.
    SELECT drug_code, tc_atc_number, tc_atc
    FROM (
        SELECT
            tc.drug_code,
            TRIM(tc.tc_atc_number) AS tc_atc_number,
            TRIM(tc.tc_atc)        AS tc_atc,
            ROW_NUMBER() OVER (
                PARTITION BY tc.drug_code
                ORDER BY TRIM(tc.tc_atc_number)
            ) AS rn
        FROM dim_therapeutic_class AS tc
        WHERE NULLIF(TRIM(tc.tc_atc_number), '') IS NOT NULL
    )
    WHERE rn = 1
),
lifespan AS (
    SELECT
        e.drug_code,
        COALESCE(UPPER(substr(p.tc_atc_number, 1, 1)), '?') AS atc_group_code,
        (julianday(e.exit_date) - julianday(l.market_date)) / 365.25 AS years_on_market
    FROM exit_event AS e
    JOIN launch     AS l ON l.drug_code = e.drug_code
    LEFT JOIN primary_atc AS p ON p.drug_code = e.drug_code
    WHERE julianday(e.exit_date)  IS NOT NULL
      AND julianday(l.market_date) IS NOT NULL
      AND julianday(e.exit_date) >= julianday(l.market_date)
),
ranked AS (
    SELECT
        atc_group_code,
        years_on_market,
        ROW_NUMBER() OVER (PARTITION BY atc_group_code ORDER BY years_on_market) AS rn,
        COUNT(*)     OVER (PARTITION BY atc_group_code)                          AS n
    FROM lifespan
),
median AS (
    -- Classic median-without-a-median-function: average the middle one or two
    -- rows of each partition. Works for both odd and even group sizes.
    SELECT
        atc_group_code,
        AVG(years_on_market) AS median_years_on_market
    FROM ranked
    WHERE rn IN ((n + 1) / 2, (n + 2) / 2)
    GROUP BY atc_group_code
)
SELECT
    l.atc_group_code,
    CASE l.atc_group_code
        WHEN 'A' THEN 'Alimentary tract and metabolism'
        WHEN 'B' THEN 'Blood and blood forming organs'
        WHEN 'C' THEN 'Cardiovascular system'
        WHEN 'D' THEN 'Dermatologicals'
        WHEN 'G' THEN 'Genito-urinary system and sex hormones'
        WHEN 'H' THEN 'Systemic hormonal preparations'
        WHEN 'J' THEN 'Antiinfectives for systemic use'
        WHEN 'L' THEN 'Antineoplastic and immunomodulating agents'
        WHEN 'M' THEN 'Musculo-skeletal system'
        WHEN 'N' THEN 'Nervous system'
        WHEN 'P' THEN 'Antiparasitic products'
        WHEN 'Q' THEN 'Veterinary (ATCvet)'
        WHEN 'R' THEN 'Respiratory system'
        WHEN 'S' THEN 'Sensory organs'
        WHEN 'V' THEN 'Various'
        ELSE 'Unclassified'
    END                                          AS atc_group_name,
    COUNT(*)                                     AS products_exited,
    ROUND(AVG(l.years_on_market), 2)             AS avg_years_on_market,
    ROUND(MIN(m.median_years_on_market), 2)      AS median_years_on_market,
    ROUND(MIN(l.years_on_market), 2)             AS shortest_years,
    ROUND(MAX(l.years_on_market), 2)             AS longest_years
FROM lifespan AS l
JOIN median   AS m ON m.atc_group_code = l.atc_group_code
GROUP BY l.atc_group_code, atc_group_name
ORDER BY products_exited DESC, l.atc_group_code;


-- name: market_concentration
-- question: How concentrated is the Canadian drug market? Which companies hold
--           the largest share of currently marketed products, and how much of
--           the market do the top N of them account for in total?
-- technique: CTE chain + ROW_NUMBER() for the rank, SUM() OVER () for the
--            denominator and a running SUM() OVER (ORDER BY ...) for the
--            cumulative share. This is a Pareto / market-share table.
-- param: limit = 20
WITH marketed AS (
    SELECT
        d.drug_code,
        UPPER(TRIM(d.company_name)) AS company_name
    FROM dim_drug AS d
    JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
    WHERE UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
      AND NULLIF(TRIM(d.company_name), '') IS NOT NULL
),
per_company AS (
    SELECT
        company_name,
        COUNT(DISTINCT drug_code) AS marketed_products
    FROM marketed
    GROUP BY company_name
),
ranked AS (
    SELECT
        company_name,
        marketed_products,
        ROW_NUMBER() OVER (
            ORDER BY marketed_products DESC, company_name
        ) AS market_rank,
        SUM(marketed_products) OVER () AS total_marketed,
        SUM(marketed_products) OVER (
            ORDER BY marketed_products DESC, company_name
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS running_products
    FROM per_company
)
SELECT
    market_rank,
    company_name,
    marketed_products,
    ROUND(100.0 * marketed_products / NULLIF(total_marketed, 0), 2) AS pct_of_market,
    ROUND(100.0 * running_products  / NULLIF(total_marketed, 0), 2) AS cumulative_pct_of_market
FROM ranked
ORDER BY market_rank
LIMIT :limit;


-- name: single_supplier_ingredients
-- question: Which active ingredients are currently supplied to Canada by only
--           ONE company?
-- why this matters: this is the sharpest supply-risk signal in the whole
--           dataset. If a single firm markets every product containing an
--           ingredient, then one plant shutdown, one recall, or one commercial
--           decision removes that molecule from the country entirely -- there
--           is no second manufacturer to absorb the demand. Health Canada and
--           provincial formularies watch exactly this number.
-- technique: CTE + COUNT(DISTINCT ...) with the "= 1" test applied after
--            aggregation. MIN() over a single-supplier group returns that one
--            supplier's name without needing a correlated subquery.
-- gotcha: the normalisation of ingredient_name happens in its own CTE rather
--            than inline in the GROUP BY. SQLite resolves a GROUP BY identifier
--            against the SOURCE columns before the output aliases, so writing
--            "UPPER(TRIM(ingredient_name)) AS ingredient_name ... GROUP BY
--            ingredient_name" would silently group on the RAW value and split
--            'Acetaminophen' from 'ACETAMINOPHEN'. Normalise first, group after.
-- param: limit = 100
WITH marketed AS (
    SELECT
        d.drug_code,
        UPPER(TRIM(d.company_name)) AS company_name
    FROM dim_drug AS d
    JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
    WHERE UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
      AND NULLIF(TRIM(d.company_name), '') IS NOT NULL
),
ingredient AS (
    SELECT
        ai.drug_code,
        UPPER(TRIM(ai.ingredient_name)) AS ingredient_name
    FROM dim_active_ingredient AS ai
    WHERE NULLIF(TRIM(ai.ingredient_name), '') IS NOT NULL
),
ingredient_supply AS (
    SELECT
        i.ingredient_name,
        COUNT(DISTINCT m.company_name) AS supplier_count,
        COUNT(DISTINCT m.drug_code)    AS marketed_products,
        MIN(m.company_name)            AS sole_supplier
    FROM ingredient AS i
    JOIN marketed AS m ON m.drug_code = i.drug_code
    GROUP BY i.ingredient_name
)
SELECT
    ingredient_name,
    sole_supplier,
    supplier_count,
    marketed_products
FROM ingredient_supply
WHERE supplier_count = 1
ORDER BY marketed_products ASC, ingredient_name
LIMIT :limit;


-- name: ingredient_market_depth
-- question: How thin is the supplier base behind each active ingredient, and
--           which ingredients sit in the most fragile quartile?
-- technique: NTILE(4) to bucket ingredients by supply depth, plus a CASE band
--            that an analyst can read without knowing what a quartile is.
-- param: limit = 100
WITH marketed AS (
    SELECT
        d.drug_code,
        UPPER(TRIM(d.company_name)) AS company_name
    FROM dim_drug AS d
    JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
    WHERE UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
      AND NULLIF(TRIM(d.company_name), '') IS NOT NULL
),
ingredient AS (
    -- Normalise before grouping -- see the gotcha note on
    -- single_supplier_ingredients for why this is a separate CTE.
    SELECT
        ai.drug_code,
        UPPER(TRIM(ai.ingredient_name)) AS ingredient_name
    FROM dim_active_ingredient AS ai
    WHERE NULLIF(TRIM(ai.ingredient_name), '') IS NOT NULL
),
depth AS (
    SELECT
        i.ingredient_name,
        COUNT(DISTINCT m.company_name) AS supplier_count,
        COUNT(DISTINCT m.drug_code)    AS marketed_products
    FROM ingredient AS i
    JOIN marketed AS m ON m.drug_code = i.drug_code
    GROUP BY i.ingredient_name
)
SELECT
    ingredient_name,
    supplier_count,
    marketed_products,
    NTILE(4) OVER (ORDER BY supplier_count, marketed_products) AS supply_depth_quartile,
    CASE
        WHEN supplier_count = 1 THEN 'Single supplier -- high risk'
        WHEN supplier_count <= 3 THEN 'Thin -- 2 to 3 suppliers'
        ELSE 'Competitive -- 4 or more suppliers'
    END AS risk_band
FROM depth
ORDER BY supplier_count ASC, marketed_products ASC, ingredient_name
LIMIT :limit;


-- name: therapeutic_class_summary
-- question: How is the marketed Canadian drug catalogue distributed across the
--           14 ATC anatomical main groups?
-- technique: CTE + substr() on the hierarchical ATC code, a CASE lookup for
--            the human-readable label, and SUM(COUNT(*)) OVER () to get each
--            group's share of the total in a single pass.
WITH marketed AS (
    SELECT d.drug_code
    FROM dim_drug AS d
    JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
    WHERE UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
),
primary_atc AS (
    -- One ATC row per product, chosen deterministically, so products with
    -- several classifications are not counted twice.
    SELECT drug_code, atc_group_code
    FROM (
        SELECT
            tc.drug_code,
            UPPER(substr(TRIM(tc.tc_atc_number), 1, 1)) AS atc_group_code,
            ROW_NUMBER() OVER (
                PARTITION BY tc.drug_code
                ORDER BY TRIM(tc.tc_atc_number)
            ) AS rn
        FROM dim_therapeutic_class AS tc
        WHERE NULLIF(TRIM(tc.tc_atc_number), '') IS NOT NULL
    )
    WHERE rn = 1
),
classified AS (
    SELECT
        m.drug_code,
        COALESCE(p.atc_group_code, '?') AS atc_group_code
    FROM marketed AS m
    LEFT JOIN primary_atc AS p ON p.drug_code = m.drug_code
)
SELECT
    atc_group_code,
    CASE atc_group_code
        WHEN 'A' THEN 'Alimentary tract and metabolism'
        WHEN 'B' THEN 'Blood and blood forming organs'
        WHEN 'C' THEN 'Cardiovascular system'
        WHEN 'D' THEN 'Dermatologicals'
        WHEN 'G' THEN 'Genito-urinary system and sex hormones'
        WHEN 'H' THEN 'Systemic hormonal preparations'
        WHEN 'J' THEN 'Antiinfectives for systemic use'
        WHEN 'L' THEN 'Antineoplastic and immunomodulating agents'
        WHEN 'M' THEN 'Musculo-skeletal system'
        WHEN 'N' THEN 'Nervous system'
        WHEN 'P' THEN 'Antiparasitic products'
        WHEN 'Q' THEN 'Veterinary (ATCvet)'
        WHEN 'R' THEN 'Respiratory system'
        WHEN 'S' THEN 'Sensory organs'
        WHEN 'V' THEN 'Various'
        ELSE 'Unclassified / no ATC code'
    END                                                     AS atc_group_name,
    COUNT(*)                                                AS marketed_products,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)      AS pct_of_marketed
FROM classified
GROUP BY atc_group_code, atc_group_name
ORDER BY marketed_products DESC, atc_group_code;


-- name: product_class_split
-- question: How does the catalogue split between human, veterinary, biologic,
--           radiopharmaceutical and disinfectant products, and how much of each
--           class is still actively marketed?
-- technique: conditional aggregation (SUM(CASE ...)) plus SUM(COUNT(*)) OVER ()
--            for the share column -- one scan, no self-join. The class label is
--            normalised in a CTE first so the GROUP BY cannot bind to the raw
--            dim_drug.class_name column instead of the cleaned alias.
WITH classified AS (
    SELECT
        UPPER(TRIM(COALESCE(NULLIF(TRIM(d.class_name), ''), 'UNSPECIFIED'))) AS class_name,
        UPPER(TRIM(COALESCE(cs.status, '')))                                 AS current_status
    FROM dim_drug AS d
    LEFT JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
)
SELECT
    c.class_name,
    COUNT(*)                                           AS total_products,
    SUM(CASE WHEN c.current_status = 'MARKETED'
             THEN 1 ELSE 0 END)                        AS marketed_products,
    SUM(CASE WHEN c.current_status LIKE 'CANCELLED%'
               OR c.current_status = 'DORMANT'
             THEN 1 ELSE 0 END)                        AS exited_products,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_catalogue
FROM classified AS c
GROUP BY c.class_name
ORDER BY total_products DESC, c.class_name;


-- name: dosage_form_distribution
-- question: Which pharmaceutical dosage forms dominate the marketed catalogue?
-- technique: fan-out join handled with COUNT(DISTINCT drug_code) -- a product
--            can have several forms, so a plain COUNT(*) would overstate it.
-- param: limit = 25
WITH marketed AS (
    SELECT d.drug_code
    FROM dim_drug AS d
    JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
    WHERE UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
)
SELECT
    UPPER(TRIM(COALESCE(NULLIF(TRIM(f.pharmaceutical_form_name), ''), 'UNSPECIFIED'))) AS form_name,
    COUNT(DISTINCT f.drug_code)                                                        AS marketed_products
FROM dim_form AS f
JOIN marketed AS m ON m.drug_code = f.drug_code
GROUP BY form_name
ORDER BY marketed_products DESC, form_name
LIMIT :limit;


-- name: route_distribution
-- question: By which routes of administration are marketed Canadian products
--           given, and what share of the catalogue does each route represent?
-- technique: same fan-out discipline as the form query, plus a window-function
--            share column.
-- param: limit = 25
WITH marketed AS (
    SELECT d.drug_code
    FROM dim_drug AS d
    JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
    WHERE UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
),
per_route AS (
    SELECT
        UPPER(TRIM(COALESCE(NULLIF(TRIM(r.route_of_administration_name), ''), 'UNSPECIFIED'))) AS route_name,
        COUNT(DISTINCT r.drug_code)                                                             AS marketed_products
    FROM dim_route AS r
    JOIN marketed AS m ON m.drug_code = r.drug_code
    GROUP BY route_name
)
SELECT
    route_name,
    marketed_products,
    ROUND(100.0 * marketed_products / SUM(marketed_products) OVER (), 2) AS pct_of_route_assignments
FROM per_route
ORDER BY marketed_products DESC, route_name
LIMIT :limit;


-- name: prescription_vs_otc
-- question: How much of the marketed catalogue is prescription-only, available
--           over the counter, or a controlled substance?
-- technique: LEFT JOIN plus MAX(CASE ...) flags collapsed to one row per
--            product, then a CASE ladder with an explicit precedence. The LEFT
--            JOIN matters: a product with NO schedule row is a real category in
--            the DPD, not a data error, and an INNER JOIN would hide it.
-- data note: the DPD spells over-the-counter as 'NON-PRESCRIPTION DRUGS', not
--            'OTC'. Both spellings are accepted here because the vocabulary is
--            not contractual -- verify against dim_schedule before relying on
--            these buckets, e.g.
--              SELECT schedule_name, COUNT(*) FROM dim_schedule GROUP BY 1;
WITH marketed AS (
    SELECT d.drug_code
    FROM dim_drug AS d
    JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
    WHERE UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
),
schedule AS (
    SELECT
        s.drug_code,
        UPPER(TRIM(COALESCE(s.schedule_name, ''))) AS schedule_name
    FROM dim_schedule AS s
    WHERE NULLIF(TRIM(s.schedule_name), '') IS NOT NULL
),
flags AS (
    SELECT
        m.drug_code,
        MAX(CASE WHEN s.schedule_name IN ('PRESCRIPTION', 'PRESCRIPTION RECOMMENDED')
                 THEN 1 ELSE 0 END) AS is_prescription,
        MAX(CASE WHEN s.schedule_name IN ('NON-PRESCRIPTION DRUGS', 'NON-PRESCRIPTION', 'OTC')
                 THEN 1 ELSE 0 END) AS is_otc,
        MAX(CASE WHEN s.schedule_name LIKE 'NARCOTIC%'
                   OR s.schedule_name LIKE 'CONTROLLED DRUGS%'
                   OR s.schedule_name LIKE 'TARGETED SUBSTANCES%'
                 THEN 1 ELSE 0 END) AS is_controlled,
        MAX(CASE WHEN s.schedule_name = 'HOMEOPATHIC'
                 THEN 1 ELSE 0 END) AS is_homeopathic,
        COUNT(s.drug_code)          AS named_schedule_rows
    FROM marketed AS m
    LEFT JOIN schedule AS s ON s.drug_code = m.drug_code
    GROUP BY m.drug_code
)
SELECT
    CASE
        WHEN is_controlled = 1        THEN 'Controlled substance (CDSA)'
        WHEN is_prescription = 1      THEN 'Prescription'
        WHEN is_otc = 1               THEN 'Non-prescription (OTC)'
        WHEN is_homeopathic = 1       THEN 'Homeopathic'
        WHEN named_schedule_rows > 0  THEN 'Other schedule (ethical / Schedule C or D)'
        ELSE 'No schedule listed'
    END                                                AS access_category,
    COUNT(*)                                           AS marketed_products,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_marketed
FROM flags
GROUP BY access_category
ORDER BY marketed_products DESC, access_category;


-- name: manufacturer_geography
-- question: How much of Canada's marketed drug supply is held by companies
--           registered outside the country?
-- technique: ROW_NUMBER() to pick one address per company before joining (the
--            company register can list a firm more than once), then a LEFT
--            JOIN so unmatched companies stay visible instead of vanishing.
-- note: dim_drug carries a free-text company_name and dim_company is keyed by
--       company_code; the source data does not link them, so the join is on
--       UPPER(TRIM(name)). Unmatched rows are reported, not silently dropped.
WITH company_country AS (
    SELECT company_key, country_name
    FROM (
        SELECT
            UPPER(TRIM(c.company_name)) AS company_key,
            UPPER(TRIM(COALESCE(NULLIF(TRIM(c.country_name), ''), 'UNKNOWN'))) AS country_name,
            ROW_NUMBER() OVER (
                PARTITION BY UPPER(TRIM(c.company_name))
                ORDER BY c.company_code
            ) AS rn
        FROM dim_company AS c
        WHERE NULLIF(TRIM(c.company_name), '') IS NOT NULL
    )
    WHERE rn = 1
),
marketed AS (
    SELECT
        d.drug_code,
        UPPER(TRIM(d.company_name)) AS company_key
    FROM dim_drug AS d
    JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
    WHERE UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
      AND NULLIF(TRIM(d.company_name), '') IS NOT NULL
),
joined AS (
    SELECT
        m.drug_code,
        COALESCE(cc.country_name, 'NOT IN COMPANY REGISTER') AS country_name,
        CASE
            WHEN cc.country_name IS NULL     THEN 'Unmatched'
            WHEN cc.country_name = 'CANADA'  THEN 'Domestic (Canada)'
            ELSE 'Foreign'
        END AS origin
    FROM marketed AS m
    LEFT JOIN company_country AS cc ON cc.company_key = m.company_key
)
SELECT
    origin,
    country_name,
    COUNT(*)                                           AS marketed_products,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct_of_marketed
FROM joined
GROUP BY origin, country_name
ORDER BY marketed_products DESC, country_name;


-- name: company_exit_risk
-- question: Which companies have retired the largest share of their Canadian
--           portfolio, and are any of them large enough for that to matter?
-- technique: CTE chain + RANK(). Note the ordering of evaluation: WHERE runs
--            BEFORE the window function, so the rank is over the filtered set
--            of companies that clear the minimum portfolio size -- which is
--            what we want, and worth saying out loud in an interview.
-- param: min_portfolio = 1
-- param: limit = 25
WITH portfolio AS (
    SELECT
        UPPER(TRIM(d.company_name)) AS company_name,
        d.drug_code
    FROM dim_drug AS d
    WHERE NULLIF(TRIM(d.company_name), '') IS NOT NULL
),
current_state AS (
    SELECT
        p.company_name,
        p.drug_code,
        CASE WHEN UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
             THEN 1 ELSE 0 END AS is_marketed,
        CASE WHEN UPPER(TRIM(COALESCE(cs.status, ''))) LIKE 'CANCELLED%'
               OR UPPER(TRIM(COALESCE(cs.status, ''))) = 'DORMANT'
             THEN 1 ELSE 0 END AS is_exited
    FROM portfolio AS p
    LEFT JOIN v_current_status AS cs ON cs.drug_code = p.drug_code
),
per_company AS (
    SELECT
        company_name,
        COUNT(*)        AS total_products,
        SUM(is_marketed) AS marketed_products,
        SUM(is_exited)   AS exited_products
    FROM current_state
    GROUP BY company_name
)
SELECT
    RANK() OVER (ORDER BY exited_products DESC) AS exit_rank,
    company_name,
    total_products,
    marketed_products,
    exited_products,
    ROUND(100.0 * exited_products / NULLIF(total_products, 0), 1) AS pct_portfolio_exited
FROM per_company
WHERE total_products >= :min_portfolio
ORDER BY exited_products DESC, company_name
LIMIT :limit;


-- name: recall_volume_by_year
-- question: How many health-product recalls were published each year, and how
--           does each year compare with the one before it?
-- technique: CTE + LAG() over the yearly counts.
WITH dated AS (
    SELECT
        substr(TRIM(COALESCE(NULLIF(TRIM(r.start_date), ''), r.date_published)), 1, 4) AS recall_year
    FROM doc_recall AS r
    WHERE TRIM(COALESCE(NULLIF(TRIM(r.start_date), ''), r.date_published, ''))
          GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*'
),
per_year AS (
    SELECT recall_year, COUNT(*) AS recalls
    FROM dated
    GROUP BY recall_year
),
with_previous AS (
    SELECT
        recall_year,
        recalls,
        LAG(recalls) OVER (ORDER BY recall_year) AS prev_year_recalls
    FROM per_year
)
SELECT
    recall_year,
    recalls,
    prev_year_recalls,
    recalls - prev_year_recalls AS change_vs_prev_year,
    ROUND(100.0 * (recalls - prev_year_recalls) / NULLIF(prev_year_recalls, 0), 1)
        AS pct_change_vs_prev_year
FROM with_previous
ORDER BY recall_year;


-- name: recalls_by_company
-- question: Which drug companies are named in health-product recall notices,
--           and how big is the Canadian portfolio behind each of them?
-- technique: a text-to-dimension bridge. There is no key linking a recall
--            notice to a drug product, so recall text is matched against known
--            company names with LIKE.
-- gotcha: matching the FULL legal name fails almost every time. The catalogue
--            says 'MINT PHARMACEUTICALS INC' while the recall headline says
--            "Mint Pharmaceuticals ... product recall". So the name is first
--            cut back to a stem at the first legal-form token ('INC', 'ULC',
--            'LIMITED', 'CANADA', ...) using a VALUES list of tokens and
--            MIN(instr(...)) to find the earliest cut point. Stems shorter than
--            :min_name_length characters are dropped, because a 4-letter stem
--            matches half the English language. Treat the result as a candidate
--            list for human review, not as ground truth.
-- param: min_name_length = 6
-- param: limit = 50
WITH legal_token(token) AS (
    VALUES ('INC'), ('INC.'), ('INCORPORATED'), ('LIMITED'), ('LIMITEE'),
           ('LTD'), ('LTD.'), ('LTEE'), ('ULC'), ('LLC'), ('LP'), ('L.P.'),
           ('CORPORATION'), ('CORP'), ('CORP.'), ('COMPANY'), ('CO.'),
           ('GMBH'), ('AG'), ('A.G.'), ('S.A.'), ('SA'), ('PLC'), ('NV'),
           ('CANADA'), ('USA'), ('INTERNATIONAL'), ('DIVISION'), ('DBA')
),
drug_company AS (
    -- Normalise the company name in its own step: SQLite would otherwise
    -- resolve "GROUP BY company_name" to the raw dim_drug column and split one
    -- firm into several groups on casing and padding alone.
    SELECT
        UPPER(TRIM(d.company_name)) AS company_name,
        d.drug_code
    FROM dim_drug AS d
    WHERE NULLIF(TRIM(d.company_name), '') IS NOT NULL
),
company_portfolio AS (
    SELECT
        dc.company_name,
        COUNT(*)                    AS total_products,
        SUM(CASE WHEN UPPER(TRIM(COALESCE(cs.status, ''))) = 'MARKETED'
                 THEN 1 ELSE 0 END) AS marketed_products
    FROM drug_company AS dc
    LEFT JOIN v_current_status AS cs ON cs.drug_code = dc.drug_code
    GROUP BY dc.company_name
),
company_stem AS (
    -- instr() returns 0 when the token is absent, so NULLIF(...) turns misses
    -- into NULL and MIN() then picks the EARLIEST real cut point. COALESCE
    -- falls back to the whole name when no legal token is present at all.
    SELECT
        p.company_name,
        p.total_products,
        p.marketed_products,
        TRIM(substr(
            p.company_name,
            1,
            COALESCE(
                MIN(NULLIF(instr(p.company_name || ' ', ' ' || t.token || ' '), 0)),
                length(p.company_name)
            )
        )) AS company_stem
    FROM company_portfolio AS p
    LEFT JOIN legal_token AS t
           ON instr(p.company_name || ' ', ' ' || t.token || ' ') > 0
    GROUP BY p.company_name, p.total_products, p.marketed_products
),
usable AS (
    SELECT *
    FROM company_stem
    WHERE length(company_stem) >= :min_name_length
),
matched AS (
    SELECT
        u.company_name,
        u.company_stem,
        u.total_products,
        u.marketed_products,
        r.recall_id,
        COALESCE(NULLIF(TRIM(r.start_date), ''), TRIM(COALESCE(r.date_published, ''))) AS recall_date
    FROM doc_recall AS r
    JOIN usable AS u
      -- Leading space on both sides forces the stem to start on a word
      -- boundary. Without it the stem 'NT PHARMA' matches inside
      -- "Mint Pharmaceuticals ..." and invents a recall for the wrong firm.
      ON ' ' || UPPER(r.title) LIKE '% ' || u.company_stem || '%'
)
SELECT
    company_name,
    company_stem,
    total_products,
    marketed_products,
    COUNT(DISTINCT recall_id) AS recall_notices,
    MIN(recall_date)          AS first_recall_date,
    MAX(recall_date)          AS last_recall_date
FROM matched
GROUP BY company_name, company_stem, total_products, marketed_products
ORDER BY recall_notices DESC, company_name
LIMIT :limit;


-- name: recalls_by_product
-- question: Which specific products can a recall notice be tied to by brand
--           name, and what is that product's current market status?
-- technique: the second half of the text-to-dimension bridge. Where
--            recalls_by_company matches the firm, this matches the BRAND, which
--            is what most recall headlines actually lead with ("Baciject ...",
--            "Riva-Risperidone ..."). The match is anchored to a word boundary
--            and brands shorter than :min_name_length are dropped, both to keep
--            false positives down. Output is still a candidate list: a generic
--            brand such as "SUNSCREEN" will match text that is not about it.
-- param: min_name_length = 8
-- param: limit = 50
WITH brand AS (
    SELECT
        d.drug_code,
        d.drug_identification_number,
        UPPER(TRIM(d.brand_name)) AS brand_name,
        UPPER(TRIM(COALESCE(d.company_name, ''))) AS company_name
    FROM dim_drug AS d
    WHERE NULLIF(TRIM(d.brand_name), '') IS NOT NULL
      AND length(TRIM(d.brand_name)) >= :min_name_length
),
matched AS (
    SELECT
        b.drug_code,
        b.drug_identification_number,
        b.brand_name,
        b.company_name,
        r.recall_id,
        r.title,
        COALESCE(NULLIF(TRIM(r.start_date), ''), TRIM(COALESCE(r.date_published, ''))) AS recall_date
    FROM doc_recall AS r
    JOIN brand AS b
      ON ' ' || UPPER(r.title) LIKE '% ' || b.brand_name || '%'
)
SELECT
    m.recall_id,
    m.recall_date,
    m.title,
    m.brand_name,
    COUNT(DISTINCT m.drug_code) AS matched_products,
    COUNT(DISTINCT m.company_name) AS matched_companies,
    MIN(m.company_name)         AS example_company,
    MIN(m.drug_identification_number) AS example_din
FROM matched AS m
GROUP BY m.recall_id, m.recall_date, m.title, m.brand_name
ORDER BY m.recall_date DESC, m.brand_name
LIMIT :limit;


-- name: recent_recalls
-- question: What are the most recent health-product recalls on file?
-- technique: straightforward, but note the COALESCE date fallback and the
--            substr() truncation of full_text so the dashboard is not handed
--            a 40 KB string per row.
-- param: limit = 25
SELECT
    r.recall_id,
    COALESCE(NULLIF(TRIM(r.start_date), ''), TRIM(COALESCE(r.date_published, ''))) AS recall_date,
    r.title,
    r.category,
    r.url,
    substr(TRIM(r.full_text), 1, 300) AS excerpt
FROM doc_recall AS r
ORDER BY recall_date DESC, r.recall_id
LIMIT :limit;


-- name: drug_search
-- question: Which products match a free-text search across brand name, company,
--           DIN and active ingredient?
-- technique: parameterised LIKE. The search term is BOUND (:term), never
--            concatenated into the SQL text, so a term containing a quote is
--            just a literal quote and not an injection.
-- param: term =
-- param: limit = 50
WITH matches AS (
    SELECT DISTINCT d.drug_code
    FROM dim_drug AS d
    LEFT JOIN dim_active_ingredient AS ai ON ai.drug_code = d.drug_code
    WHERE UPPER(COALESCE(d.brand_name, ''))                 LIKE '%' || UPPER(:term) || '%'
       OR UPPER(COALESCE(d.company_name, ''))               LIKE '%' || UPPER(:term) || '%'
       OR UPPER(COALESCE(ai.ingredient_name, ''))           LIKE '%' || UPPER(:term) || '%'
       OR COALESCE(d.drug_identification_number, '')        LIKE '%' || :term || '%'
)
SELECT
    d.drug_code,
    d.drug_identification_number,
    d.brand_name,
    d.company_name,
    d.class_name,
    cs.status               AS current_status,
    cs.history_date         AS current_status_date,
    cs.original_market_date AS original_market_date
FROM matches AS m
JOIN dim_drug AS d ON d.drug_code = m.drug_code
LEFT JOIN v_current_status AS cs ON cs.drug_code = d.drug_code
ORDER BY d.brand_name, d.drug_code
LIMIT :limit;


-- name: company_portfolio
-- question: For a given company, what does its Canadian portfolio look like by
--           current status, and when did it last change?
-- technique: parameterised LIKE on the company name plus grouped aggregation.
-- param: company =
-- param: limit = 50
WITH company_drugs AS (
    SELECT
        UPPER(TRIM(d.company_name)) AS company_name,
        d.drug_code
    FROM dim_drug AS d
    WHERE NULLIF(TRIM(d.company_name), '') IS NOT NULL
      AND UPPER(TRIM(d.company_name)) LIKE '%' || UPPER(TRIM(:company)) || '%'
)
SELECT
    cd.company_name,
    UPPER(TRIM(COALESCE(NULLIF(TRIM(cs.status), ''), 'NO STATUS ON FILE'))) AS current_status,
    COUNT(*)                    AS products,
    MIN(cs.history_date)        AS earliest_status_date,
    MAX(cs.history_date)        AS latest_status_date
FROM company_drugs AS cd
LEFT JOIN v_current_status AS cs ON cs.drug_code = cd.drug_code
GROUP BY cd.company_name, current_status
ORDER BY cd.company_name, products DESC, current_status
LIMIT :limit;
