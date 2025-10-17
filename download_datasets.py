#!/usr/bin/env python3
"""
Dataset Download Script

This script downloads datasets from Hugging Face and saves them as CSV files
in the datasets folder for use with the annotation interface.
"""

import os
import pandas as pd
from datasets import load_dataset
from pathlib import Path
import argparse

# Create datasets directory if it doesn't exist
DATASETS_DIR = "datasets"
os.makedirs(DATASETS_DIR, exist_ok=True)

def download_dataset(dataset_name, split="train", text_column=None, output_name=None):
    """
    Download a dataset from Hugging Face and save as CSV
    
    Args:
        dataset_name: Name of the HF dataset
        split: Dataset split to download
        text_column: Name of the text column (will be renamed to 'text')
        output_name: Name for the output file (without .csv extension)
    """
    try:
        print(f"Loading dataset: {dataset_name}")
        dataset = load_dataset(dataset_name, split=split)
        
        # Convert to pandas DataFrame
        df = dataset.to_pandas()
        
        # Rename text column if specified
        if text_column and text_column in df.columns:
            df = df.rename(columns={text_column: 'text'})
        elif 'prompt' in df.columns:
            df = df.rename(columns={'prompt': 'text'})
        
        # Ensure we have a text column
        if 'text' not in df.columns:
            print(f"Warning: No 'text' column found. Available columns: {df.columns.tolist()}")
            # Use the first string column as text
            for col in df.columns:
                if df[col].dtype == 'object':
                    df = df.rename(columns={col: 'text'})
                    print(f"Using column '{col}' as text column")
                    break
        
        # Generate output filename
        if output_name:
            filename = f"{output_name}.csv"
        else:
            # Clean dataset name for filename
            clean_name = dataset_name.replace('/', '_').replace('-', '_')
            filename = f"{clean_name}.csv"
        
        output_path = os.path.join(DATASETS_DIR, filename)
        
        # Save as CSV
        df.to_csv(output_path, index=False)
        print(f"Dataset saved to: {output_path}")
        print(f"Shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        return output_path
        
    except Exception as e:
        print(f"Error downloading dataset {dataset_name}: {str(e)}")
        return None

def main():
    parser = argparse.ArgumentParser(description="Download datasets from Hugging Face")
    parser.add_argument("dataset_name", help="Name of the HuggingFace dataset")
    parser.add_argument("--split", default="train", help="Dataset split to download")
    parser.add_argument("--text-column", help="Name of the text column to rename to 'text'")
    parser.add_argument("--output-name", help="Name for the output CSV file (without extension)")
    
    args = parser.parse_args()
    
    download_dataset(
        args.dataset_name, 
        args.split, 
        args.text_column, 
        args.output_name
    )

if __name__ == "__main__":
    # Default downloads - you can modify these or use command line
    datasets_to_download = [
        {
            "dataset_name": "Dahoas/next_synthetic_prompts",
            "split": "train",
            "text_column": "prompt",
            "output_name": "next_synthetic_prompts"
        }
    ]
    
    print("Downloading default datasets...")
    for dataset_info in datasets_to_download:
        download_dataset(**dataset_info)
    
    print("\nTo download additional datasets, use:")
    print("python download_datasets.py <dataset_name> --text-column <column_name> --output-name <output_name>")