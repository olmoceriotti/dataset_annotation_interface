import streamlit as st
import pandas as pd
import json
import os
import zipfile
import io
from pathlib import Path

# Configuration
DATASETS_DIR = "datasets"
ANNOTATIONS_DIR = "annotations"
CHECKPOINT_DIR = "checkpoints"

# Create necessary directories
os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(ANNOTATIONS_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Initialize session state
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
if 'selected_dataset' not in st.session_state:
    st.session_state.selected_dataset = None
if 'current_index' not in st.session_state:
    st.session_state.current_index = 0
if 'annotations' not in st.session_state:
    st.session_state.annotations = []
if 'loaded' not in st.session_state:
    st.session_state.loaded = False

def get_available_datasets():
    """Get list of available CSV datasets"""
    if not os.path.exists(DATASETS_DIR):
        return []
    
    csv_files = []
    for file in os.listdir(DATASETS_DIR):
        if file.endswith('.csv'):
            csv_files.append(file[:-4])  # Remove .csv extension
    return sorted(csv_files)

def load_local_dataset(dataset_name):
    """Load a dataset from local CSV file"""
    try:
        csv_path = os.path.join(DATASETS_DIR, f"{dataset_name}.csv")
        if not os.path.exists(csv_path):
            st.error(f"Dataset file not found: {csv_path}")
            return None
        
        with st.spinner(f"Loading dataset: {dataset_name}..."):
            df = pd.read_csv(csv_path)
            
            # Ensure we have a 'text' column
            if 'text' not in df.columns:
                if 'prompt' in df.columns:
                    df = df.rename(columns={'prompt': 'text'})
                else:
                    # Use first string column as text
                    for col in df.columns:
                        if df[col].dtype == 'object':
                            df = df.rename(columns={col: 'text'})
                            break
            
            if 'text' not in df.columns:
                st.error("No text column found in dataset!")
                return None
                
            return df
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        return None

def get_dataset_files(dataset_name):
    """Get file paths for a specific dataset"""
    annotations_file = os.path.join(ANNOTATIONS_DIR, f"{dataset_name}_annotations.jsonl")
    checkpoint_file = os.path.join(CHECKPOINT_DIR, f"{dataset_name}_checkpoint.json")
    return annotations_file, checkpoint_file

def load_checkpoint(dataset_name):
    """Load previous annotations and checkpoint for a specific dataset"""
    annotations = []
    current_index = 0
    
    annotations_file, checkpoint_file = get_dataset_files(dataset_name)
    
    # Load annotations
    if os.path.exists(annotations_file):
        with open(annotations_file, 'r') as f:
            for line in f:
                if line.strip():
                    annotations.append(json.loads(line))
    
    # Load checkpoint
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file, 'r') as f:
            checkpoint = json.load(f)
            current_index = checkpoint.get('current_index', 0)
    
    return annotations, current_index

def save_annotation(text, label, dataset_name):
    """Save a single annotation for a specific dataset"""
    annotation = {
        'text': text,
        'label': label,
        'index': st.session_state.current_index
    }
    
    annotations_file, checkpoint_file = get_dataset_files(dataset_name)
    
    # Append to annotations list
    st.session_state.annotations.append(annotation)
    
    # Append to file
    with open(annotations_file, 'a') as f:
        f.write(json.dumps(annotation) + '\n')
    
    # Save checkpoint
    st.session_state.current_index += 1
    with open(checkpoint_file, 'w') as f:
        json.dump({'current_index': st.session_state.current_index}, f)

def export_to_format(dataset_name):
    """Export annotations to CSV format"""
    if not st.session_state.annotations:
        return None
    
    df = pd.DataFrame(st.session_state.annotations)
    return df

def create_progress_archive(dataset_name):
    """Create a ZIP archive with all progress files for a dataset"""
    annotations_file, checkpoint_file = get_dataset_files(dataset_name)
    
    # Create a ZIP file in memory
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        # Add annotations file if it exists
        if os.path.exists(annotations_file):
            zip_file.write(annotations_file, f"{dataset_name}_annotations.jsonl")
        
        # Add checkpoint file if it exists
        if os.path.exists(checkpoint_file):
            zip_file.write(checkpoint_file, f"{dataset_name}_checkpoint.json")
    
    zip_buffer.seek(0)
    return zip_buffer.getvalue()

def extract_progress_archive(uploaded_file, dataset_name):
    """Extract progress files from uploaded ZIP archive"""
    try:
        with zipfile.ZipFile(uploaded_file, 'r') as zip_file:
            annotations_file, checkpoint_file = get_dataset_files(dataset_name)
            
            # Extract annotations file
            try:
                annotations_content = zip_file.read(f"{dataset_name}_annotations.jsonl")
                with open(annotations_file, 'wb') as f:
                    f.write(annotations_content)
            except KeyError:
                pass  # File doesn't exist in archive
            
            # Extract checkpoint file
            try:
                checkpoint_content = zip_file.read(f"{dataset_name}_checkpoint.json")
                with open(checkpoint_file, 'wb') as f:
                    f.write(checkpoint_content)
            except KeyError:
                pass  # File doesn't exist in archive
        
        return True
    except Exception as e:
        st.error(f"Error extracting progress archive: {str(e)}")
        return False

# Page config
st.set_page_config(page_title="Dataset Annotation Tool", layout="wide")

# Title
st.title("📝 Dataset Annotation Tool")

# Dataset selection
st.header("📂 Dataset Selection")
available_datasets = get_available_datasets()

if not available_datasets:
    st.warning("No datasets found! Please add CSV files to the 'datasets' folder or run the download script.")
    st.code("python download_datasets.py")
else:
    # Dataset dropdown
    selected_dataset = st.selectbox(
        "Choose a dataset to annotate:",
        available_datasets,
        index=0 if available_datasets else None,
        key="dataset_selector"
    )
    
    # Load dataset if selection changed or not loaded
    if (selected_dataset != st.session_state.selected_dataset) or not st.session_state.loaded:
        st.session_state.selected_dataset = selected_dataset
        st.session_state.dataset = load_local_dataset(selected_dataset)
        
        if st.session_state.dataset is not None:
            annotations, current_index = load_checkpoint(selected_dataset)
            st.session_state.annotations = annotations
            st.session_state.current_index = current_index
            st.session_state.loaded = True

# Sidebar with statistics and controls
with st.sidebar:
    st.header("📊 Progress")
    if st.session_state.dataset is not None and st.session_state.selected_dataset:
        total = len(st.session_state.dataset)
        annotated = st.session_state.current_index
        st.metric("Dataset", st.session_state.selected_dataset)
        st.metric("Total items", total)
        st.metric("Annotated", annotated)
        st.metric("Remaining", total - annotated)
        st.progress(annotated / total if total > 0 else 0)
        
        st.divider()
        
        # Upload/Download Progress section
        st.header("💾 Save/Load Progress")
        
        # Upload progress
        uploaded_file = st.file_uploader(
            "Upload previous progress",
            type=['zip'],
            help="Upload a ZIP file containing your previous annotation progress"
        )
        
        if uploaded_file is not None:
            if st.button("Load Progress", type="primary"):
                if extract_progress_archive(uploaded_file, st.session_state.selected_dataset):
                    st.success("Progress loaded successfully!")
                    # Reload the data
                    annotations, current_index = load_checkpoint(st.session_state.selected_dataset)
                    st.session_state.annotations = annotations
                    st.session_state.current_index = current_index
                    st.rerun()
        
        # Download progress
        if st.button("Download Progress"):
            progress_zip = create_progress_archive(st.session_state.selected_dataset)
            st.download_button(
                label="📦 Download Progress ZIP",
                data=progress_zip,
                file_name=f"{st.session_state.selected_dataset}_progress.zip",
                mime="application/zip"
            )
        
        st.divider()
        
        # Export annotations section
        st.header("� Export Annotations")
        if st.button("Export Annotations"):
            df = export_to_format(st.session_state.selected_dataset)
            if df is not None:
                # Save as CSV
                csv = df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name=f"{st.session_state.selected_dataset}_annotations.csv",
                    mime="text/csv"
                )
                st.success(f"Ready to download! {len(df)} annotations.")
            else:
                st.warning("No annotations to export yet.")
        
        st.divider()
        
        # Navigation
        st.header("🔍 Navigation")
        jump_to = st.number_input(
            "Jump to index",
            min_value=0,
            max_value=max(0, total - 1),
            value=st.session_state.current_index
        )
        if st.button("Go"):
            st.session_state.current_index = jump_to
            st.rerun()

# Main content
if st.session_state.dataset is None or not st.session_state.selected_dataset:
    if not available_datasets:
        st.info("👆 Please add datasets to get started!")
    else:
        st.info("👆 Please select a dataset to begin annotation!")
else:
    # Check if we've reached the end
    if st.session_state.current_index >= len(st.session_state.dataset):
        st.success("🎉 All items have been annotated!")
        st.balloons()
    else:
        # Get current text
        current_text = st.session_state.dataset.iloc[st.session_state.current_index]['text']
        
        # Display in a card-like format
        st.subheader(f"Item {st.session_state.current_index + 1} of {len(st.session_state.dataset)}")
        
        # Create two columns: text on left, buttons on right
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Display text in a nice card
            st.markdown(
                f"""
                <div style="
                    background-color: #f0f2f6;
                    padding: 20px;
                    border-radius: 10px;
                    border-left: 5px solid #4CAF50;
                    min-height: 200px;
                ">
                    <p style="font-size: 16px; line-height: 1.6; color: #262730;">{current_text}</p>
                </div>
                """,
                unsafe_allow_html=True
            )
        
        with col2:
            st.markdown("### Your Decision")
            
            # Yes/No buttons
            if st.button("✅ Yes", key="yes", use_container_width=True, type="primary"):
                save_annotation(current_text, "yes", st.session_state.selected_dataset)
                st.rerun()
            
            if st.button("❌ No", key="no", use_container_width=True):
                save_annotation(current_text, "no", st.session_state.selected_dataset)
                st.rerun()
            
            st.divider()
            
            # Skip button
            if st.button("⏭️ Skip", key="skip", use_container_width=True):
                st.session_state.current_index += 1
                _, checkpoint_file = get_dataset_files(st.session_state.selected_dataset)
                with open(checkpoint_file, 'w') as f:
                    json.dump({'current_index': st.session_state.current_index}, f)
                st.rerun()
        
        # Keyboard shortcuts hint
        st.caption("💡 Tip: Use the buttons to annotate each text item")

# Footer
st.divider()
st.caption("Dataset Annotation Tool - Built with Streamlit")
