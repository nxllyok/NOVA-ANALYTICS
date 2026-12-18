from src.data_loader import load_from_postgresql


def main():
    query = """
        SELECT
            s.city,
            p.category,
            COUNT(s.sale_id) AS total_transactions,
            SUM(s.quantity * s.unit_price) AS total_revenue
        FROM sales AS s
        INNER JOIN products AS p
            ON s.product_id = p.product_id
        GROUP BY s.city, p.category
        ORDER BY total_revenue DESC;
    """

    data = load_from_postgresql(query=query)

    print("\nNOVA ANALYTICS — PostgreSQL")
    print("=" * 55)
    print(data.to_string(index=False))
    print("=" * 55)
    print(f"Всего групп: {len(data)}")
    print(f"Общая выручка: {data['total_revenue'].sum():,.2f}")


if __name__ == "__main__":
    main()
