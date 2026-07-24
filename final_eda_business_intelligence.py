from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_FILE = Path("ApexPlanet_DataAnalytics_Dataset.xlsx")
SHEET_NAME = "Sales_Dataset"
OUTPUT_DIR = Path("Task2_Output")
CHART_DIR = OUTPUT_DIR / "charts"


def save_chart(filename: str) -> None:
    """Save the current Matplotlib chart inside Task2_Output/charts."""
    plt.tight_layout()
    plt.savefig(CHART_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def load_and_clean_data() -> pd.DataFrame:
    """Load, validate, and clean the retail sales dataset."""
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE.resolve()}\n"
            "Keep the Excel file and this Python file in the same folder."
        )

    excel_file = pd.ExcelFile(DATA_FILE)
    sheet = SHEET_NAME if SHEET_NAME in excel_file.sheet_names else excel_file.sheet_names[0]
    df = pd.read_excel(DATA_FILE, sheet_name=sheet)

    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.replace(" ", "_", regex=False)
    )

    required_columns = {
        "Order_ID", "Order_Date", "Customer_ID", "Customer_Name",
        "Age", "Gender", "City", "Product", "Category",
        "Quantity", "Unit_Price", "Total_Sales",
    }

    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise ValueError(
            "The dataset is missing these required columns: "
            + ", ".join(missing_columns)
        )

    text_columns = [
        "Order_ID", "Customer_ID", "Customer_Name",
        "Gender", "City", "Product", "Category",
    ]
    for column in text_columns:
        df[column] = df[column].astype("string").str.strip()

    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")

    numeric_columns = ["Age", "Quantity", "Unit_Price", "Total_Sales"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.drop_duplicates().copy()

    essential_columns = [
        "Order_ID", "Order_Date", "Customer_ID",
        "Product", "Category", "Quantity",
        "Unit_Price", "Total_Sales",
    ]
    df = df.dropna(subset=essential_columns).copy()

    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Gender"] = df["Gender"].fillna("Unknown")
    df["City"] = df["City"].fillna("Unknown")
    df["Customer_Name"] = df["Customer_Name"].fillna("Unknown")

    df = df[
        (df["Age"] > 0)
        & (df["Quantity"] > 0)
        & (df["Unit_Price"] >= 0)
        & (df["Total_Sales"] >= 0)
    ].copy()

    df["Year"] = df["Order_Date"].dt.year
    df["Month_Number"] = df["Order_Date"].dt.month
    df["Month"] = df["Order_Date"].dt.month_name()
    df["Year_Month"] = df["Order_Date"].dt.to_period("M").astype(str)

    return df


def save_cleaned_dataset(df: pd.DataFrame) -> None:
    df.to_csv(OUTPUT_DIR / "cleaned_sales_dataset.csv", index=False)
    df.to_excel(OUTPUT_DIR / "cleaned_sales_dataset.xlsx", index=False)


def create_data_quality_report(df: pd.DataFrame) -> None:
    report = pd.DataFrame({
        "Column": df.columns,
        "Data_Type": [str(dtype) for dtype in df.dtypes],
        "Missing_Values": df.isna().sum().values,
        "Unique_Values": df.nunique(dropna=True).values,
    })
    report.to_csv(OUTPUT_DIR / "data_quality_report.csv", index=False)


def create_descriptive_statistics(df: pd.DataFrame) -> None:
    numeric_columns = ["Age", "Quantity", "Unit_Price", "Total_Sales"]

    summary = df[numeric_columns].describe().T
    summary["median"] = df[numeric_columns].median()
    summary["mode"] = [
        df[column].mode().iloc[0] if not df[column].mode().empty else np.nan
        for column in numeric_columns
    ]
    summary["variance"] = df[numeric_columns].var()
    summary.to_csv(OUTPUT_DIR / "numerical_summary.csv")

    categorical_columns = ["Gender", "City", "Product", "Category"]
    rows = []

    for column in categorical_columns:
        counts = df[column].value_counts(dropna=False)
        rows.append({
            "Column": column,
            "Unique_Values": df[column].nunique(dropna=True),
            "Most_Frequent_Value": counts.index[0] if not counts.empty else None,
            "Most_Frequent_Count": int(counts.iloc[0]) if not counts.empty else 0,
        })
        counts.rename_axis(column).reset_index(name="Count").to_csv(
            OUTPUT_DIR / f"{column.lower()}_frequency.csv",
            index=False,
        )

    pd.DataFrame(rows).to_csv(
        OUTPUT_DIR / "categorical_summary.csv",
        index=False,
    )


def create_univariate_charts(df: pd.DataFrame) -> None:
    for column in ["Age", "Quantity", "Unit_Price", "Total_Sales"]:
        plt.figure(figsize=(8, 5))
        plt.hist(df[column].dropna(), bins=20, edgecolor="black")
        plt.title(f"{column.replace('_', ' ')} Distribution")
        plt.xlabel(column.replace("_", " "))
        plt.ylabel("Frequency")
        save_chart(f"{column.lower()}_histogram.png")

    for column in ["Gender", "Category", "Product", "City"]:
        counts = df[column].value_counts()
        plt.figure(figsize=(9, 5))
        counts.plot(kind="bar")
        plt.title(f"{column} Distribution")
        plt.xlabel(column)
        plt.ylabel("Number of Records")
        plt.xticks(rotation=45, ha="right")
        save_chart(f"{column.lower()}_bar_chart.png")


def create_multivariate_charts(df: pd.DataFrame) -> None:
    plt.figure(figsize=(8, 5))
    plt.scatter(df["Quantity"], df["Total_Sales"], alpha=0.6)
    plt.title("Quantity vs Total Sales")
    plt.xlabel("Quantity")
    plt.ylabel("Total Sales")
    save_chart("quantity_vs_total_sales.png")

    plt.figure(figsize=(8, 5))
    plt.scatter(df["Age"], df["Total_Sales"], alpha=0.6)
    plt.title("Age vs Total Sales")
    plt.xlabel("Customer Age")
    plt.ylabel("Total Sales")
    save_chart("age_vs_total_sales.png")

    columns = ["Age", "Quantity", "Unit_Price", "Total_Sales"]
    correlation = df[columns].corr()
    correlation.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

    plt.figure(figsize=(8, 6))
    image = plt.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(image, label="Correlation")
    plt.xticks(range(len(columns)), columns, rotation=45, ha="right")
    plt.yticks(range(len(columns)), columns)

    for row in range(len(columns)):
        for col in range(len(columns)):
            plt.text(
                col, row, f"{correlation.iloc[row, col]:.2f}",
                ha="center", va="center",
            )

    plt.title("Correlation Heatmap")
    save_chart("correlation_heatmap.png")


def create_business_analysis(df: pd.DataFrame) -> None:
    revenue_by_product = (
        df.groupby("Product", as_index=False)["Total_Sales"]
        .sum()
        .rename(columns={"Total_Sales": "Revenue"})
        .sort_values("Revenue", ascending=False)
    )

    revenue_by_category = (
        df.groupby("Category", as_index=False)["Total_Sales"]
        .sum()
        .rename(columns={"Total_Sales": "Revenue"})
        .sort_values("Revenue", ascending=False)
    )

    revenue_by_city = (
        df.groupby("City", as_index=False)["Total_Sales"]
        .sum()
        .rename(columns={"Total_Sales": "Revenue"})
        .sort_values("Revenue", ascending=False)
    )

    top_customers = (
        df.groupby(["Customer_ID", "Customer_Name"], as_index=False)["Total_Sales"]
        .sum()
        .rename(columns={"Total_Sales": "Total_Spent"})
        .sort_values("Total_Spent", ascending=False)
        .head(10)
    )

    monthly_sales = (
        df.groupby("Year_Month", as_index=False)["Total_Sales"]
        .sum()
        .rename(columns={"Total_Sales": "Revenue"})
        .sort_values("Year_Month")
    )

    gender_analysis = (
        df.groupby("Gender", as_index=False)
        .agg(
            Number_of_Orders=("Order_ID", "nunique"),
            Total_Revenue=("Total_Sales", "sum"),
            Average_Order_Value=("Total_Sales", "mean"),
        )
        .sort_values("Total_Revenue", ascending=False)
    )

    product_quantity = (
        df.groupby("Product", as_index=False)["Quantity"]
        .sum()
        .rename(columns={"Quantity": "Total_Quantity"})
        .sort_values("Total_Quantity", ascending=False)
    )

    revenue_by_product.to_csv(OUTPUT_DIR / "revenue_by_product.csv", index=False)
    revenue_by_category.to_csv(OUTPUT_DIR / "revenue_by_category.csv", index=False)
    revenue_by_city.to_csv(OUTPUT_DIR / "revenue_by_city.csv", index=False)
    top_customers.to_csv(OUTPUT_DIR / "top_10_customers.csv", index=False)
    monthly_sales.to_csv(OUTPUT_DIR / "monthly_sales_trend.csv", index=False)
    gender_analysis.to_csv(OUTPUT_DIR / "gender_sales_analysis.csv", index=False)
    product_quantity.to_csv(OUTPUT_DIR / "quantity_by_product.csv", index=False)

    for data, x, title, filename in [
        (revenue_by_product, "Product", "Revenue by Product", "revenue_by_product.png"),
        (revenue_by_category, "Category", "Revenue by Category", "revenue_by_category.png"),
        (revenue_by_city, "City", "Revenue by City", "revenue_by_city.png"),
    ]:
        plt.figure(figsize=(9, 5))
        plt.bar(data[x], data["Revenue"])
        plt.title(title)
        plt.xlabel(x)
        plt.ylabel("Revenue")
        plt.xticks(rotation=45, ha="right")
        save_chart(filename)

    plt.figure(figsize=(10, 5))
    plt.plot(monthly_sales["Year_Month"], monthly_sales["Revenue"], marker="o")
    plt.title("Monthly Sales Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45, ha="right")
    plt.grid(alpha=0.3)
    save_chart("monthly_sales_trend.png")


def create_kpi_summary(df: pd.DataFrame) -> None:
    product_revenue = df.groupby("Product")["Total_Sales"].sum()
    category_revenue = df.groupby("Category")["Total_Sales"].sum()
    city_revenue = df.groupby("City")["Total_Sales"].sum()

    kpis = {
        "Total_Revenue": round(df["Total_Sales"].sum(), 2),
        "Total_Orders": df["Order_ID"].nunique(),
        "Total_Customers": df["Customer_ID"].nunique(),
        "Average_Order_Value": round(df["Total_Sales"].mean(), 2),
        "Total_Quantity_Sold": df["Quantity"].sum(),
        "Top_Revenue_Product": product_revenue.idxmax(),
        "Top_Revenue_Category": category_revenue.idxmax(),
        "Top_Revenue_City": city_revenue.idxmax(),
    }

    pd.DataFrame(kpis.items(), columns=["KPI", "Value"]).to_csv(
        OUTPUT_DIR / "kpi_summary.csv",
        index=False,
    )


def run_sql_queries(df: pd.DataFrame) -> None:
    connection = sqlite3.connect(OUTPUT_DIR / "sales_analysis.db")

    sql_df = df.copy()
    sql_df["Order_Date"] = sql_df["Order_Date"].dt.strftime("%Y-%m-%d")
    sql_df.to_sql("Sales", connection, if_exists="replace", index=False)

    queries = {
        "01_top_5_products_by_revenue": """
            SELECT Product, ROUND(SUM(Total_Sales), 2) AS Revenue
            FROM Sales
            GROUP BY Product
            ORDER BY Revenue DESC
            LIMIT 5;
        """,
        "02_revenue_by_category": """
            SELECT Category, ROUND(SUM(Total_Sales), 2) AS Revenue
            FROM Sales
            GROUP BY Category
            ORDER BY Revenue DESC;
        """,
        "03_revenue_by_city": """
            SELECT City, ROUND(SUM(Total_Sales), 2) AS Revenue
            FROM Sales
            GROUP BY City
            ORDER BY Revenue DESC;
        """,
        "04_top_10_customers": """
            SELECT Customer_ID, Customer_Name,
                   ROUND(SUM(Total_Sales), 2) AS Total_Spent
            FROM Sales
            GROUP BY Customer_ID, Customer_Name
            ORDER BY Total_Spent DESC
            LIMIT 10;
        """,
        "05_average_order_value": """
            SELECT ROUND(AVG(Total_Sales), 2) AS Average_Order_Value
            FROM Sales;
        """,
        "06_monthly_sales_trend": """
            SELECT strftime('%Y-%m', Order_Date) AS Sales_Month,
                   ROUND(SUM(Total_Sales), 2) AS Revenue
            FROM Sales
            GROUP BY Sales_Month
            ORDER BY Sales_Month;
        """,
        "07_sales_by_gender": """
            SELECT Gender,
                   COUNT(DISTINCT Order_ID) AS Number_of_Orders,
                   ROUND(SUM(Total_Sales), 2) AS Total_Revenue,
                   ROUND(AVG(Total_Sales), 2) AS Average_Order_Value
            FROM Sales
            GROUP BY Gender
            ORDER BY Total_Revenue DESC;
        """,
        "08_product_performance": """
            SELECT Product,
                   SUM(Quantity) AS Total_Quantity_Sold,
                   COUNT(DISTINCT Order_ID) AS Number_of_Orders,
                   ROUND(SUM(Total_Sales), 2) AS Revenue,
                   ROUND(AVG(Total_Sales), 2) AS Average_Order_Value
            FROM Sales
            GROUP BY Product
            ORDER BY Revenue DESC;
        """,
    }

    for filename, query in queries.items():
        pd.read_sql_query(query, connection).to_csv(
            OUTPUT_DIR / f"{filename}.csv",
            index=False,
        )

    connection.close()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    CHART_DIR.mkdir(exist_ok=True)

    print("Loading dataset...")
    df = load_and_clean_data()

    print("Dataset loaded successfully.")
    print(f"Rows after cleaning: {df.shape[0]}")
    print(f"Columns after cleaning: {df.shape[1]}")

    print("1. Saving cleaned dataset...")
    save_cleaned_dataset(df)

    print("2. Creating data quality report...")
    create_data_quality_report(df)

    print("3. Creating descriptive statistics...")
    create_descriptive_statistics(df)

    print("4. Creating univariate charts...")
    create_univariate_charts(df)

    print("5. Creating multivariate charts...")
    create_multivariate_charts(df)

    print("6. Creating business analysis...")
    create_business_analysis(df)

    print("7. Creating KPI summary...")
    create_kpi_summary(df)

    print("8. Running SQL queries...")
    run_sql_queries(df)

    print("\n===================================")
    print("EDA and Business Intelligence analysis completed successfully.")
    print(f"Outputs saved in: {OUTPUT_DIR.resolve()}")
    print("===================================")


if __name__ == "__main__":
    main()