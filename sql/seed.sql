INSERT INTO sales (
    product_id,
    city,
    sale_date,
    quantity,
    unit_price
)
SELECT
    p.product_id,
    source.city,
    source.sale_date::DATE,
    source.quantity,
    source.unit_price
FROM (
    VALUES
        ('Laptop', 'Paris', '2026-01-05', 5, 850),
        ('Phone', 'Berlin', '2026-01-12', 12, 500),
        ('Tablet', 'Paris', '2026-02-03', 8, 300),
        ('Desk', 'Madrid', '2026-02-14', 6, 220),
        ('Chair', 'Berlin', '2026-03-01', 15, 90),
        ('Phone', 'Paris', '2026-03-10', 10, 500),
        ('Laptop', 'Madrid', '2026-04-02', 4, 850),
        ('Desk', 'Berlin', '2026-04-15', 9, 220),
        ('Chair', 'Paris', '2026-05-04', 20, 90),
        ('Phone', 'Madrid', '2026-05-18', 7, 500),
        ('Tablet', 'Berlin', '2026-06-06', 11, 300),
        ('Laptop', 'Paris', '2026-06-20', 6, 850),
        ('Chair', 'Madrid', '2026-07-03', 18, 90),
        ('Phone', 'Berlin', '2026-07-17', 9, 500),
        ('Desk', 'Paris', '2026-08-05', 7, 220),
        ('Tablet', 'Madrid', '2026-08-19', 10, 300),
        ('Laptop', 'Berlin', '2026-09-02', 3, 850),
        ('Phone', 'Paris', '2026-09-16', 13, 500),
        ('Desk', 'Madrid', '2026-10-04', 8, 220),
        ('Chair', 'Berlin', '2026-10-21', 16, 90)
) AS source(product_name, city, sale_date, quantity, unit_price)
INNER JOIN products AS p
    ON p.product_name = source.product_name;
