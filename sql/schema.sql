CREATE TABLE IF NOT EXISTS products (
    product_id SERIAL PRIMARY KEY,
    product_name VARCHAR(100) NOT NULL,
    category VARCHAR(100) NOT NULL
);

CREATE TABLE IF NOT EXISTS sales (
    sale_id SERIAL PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products(product_id),
    city VARCHAR(100) NOT NULL,
    sale_date DATE NOT NULL,
    quantity INTEGER NOT NULL CHECK (quantity > 0),
    unit_price NUMERIC(12, 2) NOT NULL CHECK (unit_price >= 0)
);

INSERT INTO products (product_name, category)
VALUES
    ('Laptop', 'Electronics'),
    ('Phone', 'Electronics'),
    ('Tablet', 'Electronics'),
    ('Desk', 'Furniture'),
    ('Chair', 'Furniture')
ON CONFLICT DO NOTHING;
