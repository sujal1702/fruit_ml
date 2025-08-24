import pandas as pd

csv_path = "D:/fruit_ml/fruit_detection/fruit_info.csv"

def get_fruit_info(fruit_name):
    df = pd.read_csv(csv_path)
    row = df[df['Fruit'].str.lower() == fruit_name.lower()]
    if not row.empty:
        return {
            'bio_name': row.iloc[0]['Biological Name'],
            'benefits': row.iloc[0]['Benefits']
        }
    return {
        'bio_name': 'Not found',
        'benefits': 'No information available.'
    }
