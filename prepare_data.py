import csv
import random
from datetime import datetime, timedelta
import os

def generate_sales_data(num_records=5000):
    random.seed(42)
    
    start_date = datetime(2021, 1, 1)
    end_date = datetime(2023, 12, 31)
    date_range = [start_date + timedelta(days=x) for x in range((end_date-start_date).days + 1)]
    
    stores = ['Store_A', 'Store_B', 'Store_C', 'Store_D']
    categories = ['Electronics', 'Clothing', 'Home & Garden', 'Toys', 'Sports']
    
    data = []
    
    for _ in range(num_records):
        date = random.choice(date_range)
        store = random.choice(stores)
        category = random.choice(categories)
        
        if category == 'Electronics':
            price = round(random.uniform(50, 1500), 2)
            quantity = random.randint(1, 5)
        elif category == 'Clothing':
            price = round(random.uniform(10, 100), 2)
            quantity = random.randint(1, 20)
        else:
            price = round(random.uniform(5, 300), 2)
            quantity = random.randint(1, 10)
            
        if date.month in [11, 12]:
            quantity = int(quantity * random.uniform(1.2, 2.0))
            
        if date.weekday() in [5, 6]:
            quantity = int(quantity * random.uniform(1.1, 1.5))
            
        total_sales = round(price * quantity, 2)
        
        data.append({
            'Transaction_ID': f"TRX_{random.randint(10000, 99999)}",
            'Date': date.strftime('%Y-%m-%d'),
            'Store': store,
            'Product_Category': category,
            'Price': price,
            'Quantity': quantity,
            'Total_Sales': total_sales
        })
        
    # Inject errors
    missing_sales_indices = random.sample(range(num_records), int(num_records * 0.05))
    missing_qty_indices = random.sample(range(num_records), int(num_records * 0.03))
    invalid_date_indices = random.sample(range(num_records), int(num_records * 0.10))
    
    for idx in missing_sales_indices:
        data[idx]['Total_Sales'] = ''
        
    for idx in missing_qty_indices:
        data[idx]['Quantity'] = ''
        
    for idx in invalid_date_indices:
        original_date = datetime.strptime(data[idx]['Date'], '%Y-%m-%d')
        format_choice = random.choice(['%d/%m/%Y', '%m-%d-%y', '%Y/%m/%d'])
        data[idx]['Date'] = original_date.strftime(format_choice)
        
    duplicates = random.choices(data, k=int(num_records * 0.04))
    data.extend(duplicates)
    random.shuffle(data)
    
    output_path = os.path.join(os.path.dirname(__file__), 'retail_sales_dataset.csv')
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['Transaction_ID', 'Date', 'Store', 'Product_Category', 'Price', 'Quantity', 'Total_Sales'])
        writer.writeheader()
        writer.writerows(data)
        
    print(f"Dataset generated successfully at: {output_path}")

if __name__ == '__main__':
    generate_sales_data()
