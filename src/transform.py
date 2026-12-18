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


def transform_orders_items(df:pd.DataFrame)->pd.DataFrame:
    
    df.columns=df.columns.str.strip().str.lower()
    initial_row_count=len(df)

    null_counts=df.isna().sum().sum()
    
    assert null_counts ==0 , f'count nulls on orders_items: {null_counts}'
    
    duplicate_count=df.duplicated().sum()
    
    assert duplicate_count==0 , f"duplicated rows: {duplicate_count} row"
    
    duplicate_composite_keys=df.duplicated(subset=['order_id','order_item_id']).sum()
    
    assert duplicate_composite_keys == 0, 'Composite Key not unique'
    
    df['shipping_limit_date']=pd.to_datetime(df['shipping_limit_date'], errors='coerce')
    
    df=df.astype({
        'order_id':'string',
        'product_id':'string',
        'seller_id':'string',
    })
    
    price_rule=(df['price'] <= 0).sum()
    assert price_rule==0, f'negative values on price:{price_rule}'
    
    
    freight_rule=(df['freight_value'] < 0).sum()
    assert freight_rule ==0, f'Negative freight values:{freight_rule}'
    
    order_item_invalid=(df['order_item_id'] <= 0).sum()
    
    if order_item_invalid > 0:
        logging.warning(f'invalid values on order_item_id:{order_item_invalid}')
    
    invalid_shipping_dates=df['shipping_limit_date'].isna().sum()
    
    if  invalid_shipping_dates>0:
        logging.warning(f"Invalid Shipping Date:{invalid_shipping_dates}")
    
    assert len(df)==initial_row_count , f"Row Count after transformation are not equivalent:{initial_row_count}"
    
    return df

def transform_order_payments(df:pd.DataFrame)->pd.DataFrame:
    
    initial_row_count=len(df)
    
    #Empty DataFrame
    assert not df.empty, "DataFrame is empty"
    
    #Missing Values
    assert df.isna().sum().sum() == 0, "Missing values found"
    
    # Data Type Casting
    df['order_id'] = df['order_id'].astype('string')
    df['payment_sequential'] = df['payment_sequential'].astype('int64')
    df['payment_type'] = df['payment_type'].astype('string')
    df['payment_installments'] = df['payment_installments'].astype('int64')
    df['payment_value'] = df['payment_value'].astype('float64')
    
    # Standardize Payment Type
    df['payment_type'] = df['payment_type'].str.strip().str.lower() 
    
    #Duplicate Rows
    assert df.duplicated().sum() == 0, "Duplicate rows found"
    
    #Duplicate Composite Key
    assert df.duplicated(
    subset=['order_id', 'payment_sequential']).sum() == 0, "Duplicate composite key found"
    
    #Invalid Payment Sequential
    assert (df['payment_sequential'] > 0).all(), "Invalid payment sequential"
    
    #Invalid Payment Value
    assert (df['payment_value'] >=0).all(), "invalid payment value"
    
    #Invalid Payment Installments
    assert (df['payment_installments'] >= 0).all(), "invalid payment installments"
    
    # Zero Payment Values
    zero_payments = (df['payment_value'] == 0).sum()

    if zero_payments > 0:
        logging.warning(f"Found {zero_payments} zero payment values")
    
    # Zero Payment Installments
    zero_installments = (df['payment_installments'] == 0).sum()

    if zero_installments > 0:
        logging.warning(f"Found {zero_installments} zero payment installments")
        
    # Zero Payment type
    undefined_payment_types = (df['payment_type'] == 'not_defined').sum()

    if undefined_payment_types > 0:
        logging.warning(f"Found {undefined_payment_types} not defined payment type")
            
    allowed_payment_types = {
        'credit_card',
        'debit_card',
        'boleto',
        'voucher',
        'not_defined'
    }
    
    
    assert (df['payment_type'].isin(allowed_payment_types)).all(),"Unknown payment type found"
    
    assert len(df)==initial_row_count , f"Row Count after transformation are not equivalent:{initial_row_count}"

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
    
    # Orders Items
    filename_orders_items='olist_order_items_dataset.parquet'
    
    df=read_bronze(filename_orders_items)
    cleaned_df=transform_orders_items(df)
    save_silver(cleaned_df,filename_orders_items)
    
    saved_df=pd.read_parquet(SILVER_PATH/filename_orders_items)
    print("Orders Items",cleaned_df.equals(saved_df))
    
    #Orders Payments
    filename_orders_payments='olist_order_payments_dataset.parquet'
    
    df=read_bronze(filename_orders_payments)
    cleaned_df=transform_order_payments(df)
    save_silver(cleaned_df,filename_orders_payments)
    
    saved_df=pd.read_parquet(SILVER_PATH/filename_orders_payments)
    print('Orders Payments',cleaned_df.equals(saved_df))
    