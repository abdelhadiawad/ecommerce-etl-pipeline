import pandas as pd 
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
    



filename = "olist_customers_dataset.parquet"

df = read_bronze(filename)

cleaned_df = transform_customers(df)

save_silver(cleaned_df, filename)

saved_df = pd.read_parquet(SILVER_PATH / filename)

print(cleaned_df.equals(saved_df))





