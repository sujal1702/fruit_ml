import os
import pandas as pd
import shutil

# Input folders
raw_path = "D:/fruit_ml/fruit_detection/raw_images"
output_path = "D:/fruit_ml/fruit_detection/converted/all_images"
os.makedirs(output_path, exist_ok=True)

# Fruit prefix and info map
fruit_info = {
    'Apple': {
        'prefix': 'a',
        'bio_name': 'Malus domestica',
        'benefits': 'Rich in fiber; supports heart health; may aid weight loss'
    },
    'Banana': {
        'prefix': 'b',
        'bio_name': 'Musa',
        'benefits': 'Aids digestion; high in potassium; supports heart health'
    },
    'Grapes': {
        'prefix': 'c',
        'bio_name': 'Vitis vinifera',
        'benefits': 'Rich in antioxidants; supports heart health; may reduce inflammation'
    },
    'Mango': {
        'prefix': 'd',
        'bio_name': 'Mangifera indica',
        'benefits': 'Rich in vitamins A and C; promotes eye health; good for skin'
    },
    'Orange': {
        'prefix': 'e',
        'bio_name': 'Citrus × sinensis',
        'benefits': 'High in vitamin C; boosts immunity; good for skin'
    },
    'Papaya': {
        'prefix': 'f',
        'bio_name': 'Carica papaya',
        'benefits': 'Boosts digestion; rich in enzymes; supports immune health'
    },
    'Pineapple': {
        'prefix': 'g',
        'bio_name': 'Ananas comosus',
        'benefits': 'Anti-inflammatory; rich in vitamin C; aids digestion'
    }
}

# Prepare CSV data
csv_data = []

for fruit, info in fruit_info.items():
    fruit_folder = os.path.join(raw_path, fruit)
    if not os.path.isdir(fruit_folder):
        print(f"Folder missing: {fruit_folder}")
        continue

    images = sorted(os.listdir(fruit_folder))[:10]  # Only first 10 images
    for idx, image in enumerate(images):
        ext = os.path.splitext(image)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png']:
            continue

        new_name = f"{info['prefix']}{idx+1}.jpg"
        src = os.path.join(fruit_folder, image)
        dst = os.path.join(output_path, new_name)
        shutil.copy(src, dst)

        csv_data.append({
            'Image': new_name,
            'Fruit': fruit,
            'Biological Name': info['bio_name'],
            'Benefits': info['benefits']
        })

# Save CSV
csv_df = pd.DataFrame(csv_data)
csv_df.to_csv("D:/fruit_ml/fruit_detection/fruit_info.csv", index=False)

print(" Images processed and fruit_info.csv created.")
