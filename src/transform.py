import pandas as pd 
import logging
from pathlib import Path


PROJECT_ROOT=Path(__file__).resolve().parent.parent
BRONZE_PATH=PROJECT_ROOT /"data"/"bronze"
SILVER_PATH=PROJECT_ROOT /'data'/'silver'


def read_bronze(filename: str)->pd.DataFrame:
    
    table_path=BRONZE_PATH/filename
    if not table_path.is_file():
        raise FileNotFoundError(f"File not found: {table_path}")
    df=pd.read_parquet(table_path)
    return df


def transform_customers(df:pd.DataFrame)->pd.DataFrame:

    # Check missing values
    assert df.isna().sum().sum() == 0, "Missing values found"

    # Check duplicate records
    assert df.duplicated().sum() == 0, "Duplicate records found"

    # Check primary key uniqueness
    assert df['customer_id'].duplicated().sum() == 0, "Duplicate customer_id found"
    
    initial_count = len(df)
    df=df.astype({
        'customer_id':'string',
        'customer_unique_id':'string',
        'customer_zip_code_prefix':'string',
        'customer_city':'string',
        'customer_state':'string'
    })
    df['customer_zip_code_prefix']=df['customer_zip_code_prefix'].str.zfill(5)  

    assert (df['customer_zip_code_prefix'].str.len() == 5).all()
    assert df['customer_zip_code_prefix'].str.isdigit().all()

    df['customer_city']=df['customer_city'].str.strip().str.lower()
    df['customer_state']=df['customer_state'].str.strip().str.lower()
    

    assert len(df) == initial_count, "Customer row count changed"
    return df


def save_silver(df:pd.DataFrame, filename:str)->None:


    SILVER_PATH.mkdir(parents=True,exist_ok=True)
    
    filepath=SILVER_PATH/filename
    
    df.to_parquet(filepath,index=False)
    



def transform_orders(df:pd.DataFrame)->pd.DataFrame:
    
    df.columns=df.columns.str.strip().str.lower()
    
    df=df.astype({
    'order_id':'string',
    'customer_id':'string',
    'order_status':'string'
    })
    dates=['order_purchase_timestamp','order_approved_at','order_delivered_carrier_date','order_delivered_customer_date','order_estimated_delivery_date']
    
    for col in dates:
        bef = df[col].isna().sum()

        df[col] = pd.to_datetime(df[col], errors='coerce')

        aft = df[col].isna().sum()

        invalid_count = aft - bef

        if invalid_count > 0:
            logging.warning(f"{col}: {invalid_count} invalid dates")
            
    df['order_status'] = df['order_status'].str.strip().str.lower()
    
    allowed_statuses = {'delivered','shipped','canceled','unavailable','invoiced','processing','created','approved'}
    
    invalid_status_count = (~df['order_status'].isin(allowed_statuses)).sum()
    
    if invalid_status_count > 0:
        logging.warning(f"Orders: {invalid_status_count} invalid statuses")  
        
    required_columns = [
    'order_id',
    'customer_id',
    'order_status',
    'order_purchase_timestamp',
    'order_estimated_delivery_date'
    ]

    for col in required_columns:
        null_count = df[col].isna().sum()

        if null_count > 0:
            logging.warning(
                f"Orders: {col} has {null_count} null values"
            )  
            
    duplicate_count = df.duplicated().sum()

    if duplicate_count > 0:
        logging.warning(f"Orders: {duplicate_count} duplicate rows")
        df = df.drop_duplicates()
    # Conditional missing dates validation

    delivered_required_dates = [
        'order_delivered_customer_date',
        'order_delivered_carrier_date',
        'order_approved_at'
    ]

    delivered_mask = df['order_status'] == 'delivered'

    for col in delivered_required_dates:
        null_count = (delivered_mask & df[col].isna()).sum()

        if null_count > 0:
            logging.warning(
                f"Orders: {null_count} delivered orders missing {col}"
            )
    # Date consistency validation

    date_rules = {
    'Approval before purchase':
        df['order_approved_at'] < df['order_purchase_timestamp'],

    'Carrier before approval':
        df['order_delivered_carrier_date'] < df['order_approved_at'],

    'Customer delivery before carrier':
        df['order_delivered_customer_date'] < df['order_delivered_carrier_date'],

    'Customer delivery before purchase':
        df['order_delivered_customer_date'] < df['order_purchase_timestamp'],

    'Estimated delivery before purchase':
        df['order_estimated_delivery_date'] < df['order_purchase_timestamp']
    }

    for rule, condition in date_rules.items():
        invalid_count = condition.sum()

        if invalid_count > 0:
            logging.warning(f"Orders: {rule}: {invalid_count} violations")
            
    # Final output validation

    assert not df.empty, "Orders DataFrame is empty"

    assert df['order_id'].notna().all(), "Null order IDs"

    assert df['order_id'].is_unique, "Duplicate order IDs"

    return df


if __name__ == "__main__":

    # Customers
    filename_customers = "olist_customers_dataset.parquet"

    df = read_bronze(filename_customers)
    cleaned_df = transform_customers(df)
    save_silver(cleaned_df, filename_customers)

    saved_df = pd.read_parquet(SILVER_PATH / filename_customers)
    print("Customers:", cleaned_df.equals(saved_df))

    # Orders
    filename_orders = "olist_orders_dataset.parquet"

    df = read_bronze(filename_orders)
    cleaned_df = transform_orders(df)
    save_silver(cleaned_df, filename_orders)

    saved_df = pd.read_parquet(SILVER_PATH / filename_orders)
    print("Orders:", cleaned_df.equals(saved_df))