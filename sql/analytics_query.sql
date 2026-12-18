SELECT
    s.city,
    p.category,
    COUNT(s.sale_id) AS total_transactions,
    SUM(s.quantity) AS total_quantity,
    SUM(s.quantity * s.unit_price) AS total_revenue,
    AVG(s.unit_price) AS average_price
FROM sales AS s
INNER JOIN products AS p
    ON s.product_id = p.product_id
GROUP BY
    s.city,
    p.category
ORDER BY
    total_revenue DESC;
