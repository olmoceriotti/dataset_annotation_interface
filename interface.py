import streamlit as st
import pandas as pd
from datasets import load_dataset, Dataset
import json
import os
from pathlib import Path

# Configuration
DATASET_NAME = "Dahoas/next_synthetic_prompts"
ANNOTATIONS_FILE = "annotations.jsonl"
CHECKPOINT_FILE = "checkpoint.json"

# Initialize session state
if 'dataset' not in st.session_state:
    st.session_state.dataset = None
if 'current_index' not in st.session_state:
    st.session_state.current_index = 0
if 'annotations' not in st.session_state:
    st.session_state.annotations = []
if 'loaded' not in st.session_state:
    st.session_state.loaded = False

def load_hf_dataset():
    """Load the dataset from Hugging Face"""
    try:
        with st.spinner("Loading dataset from Hugging Face..."):
            dataset = load_dataset("Dahoas/next_synthetic_prompts", split="train")
            # Rename 'prompt' column to 'text'
            df = dataset.to_pandas()
            if 'prompt' in df.columns:
                df = df.rename(columns={'prompt': 'text'})
            else:
                st.error("Column 'prompt' not found in dataset. Available columns: " + str(df.columns.tolist()))
                return None
            return df
    except Exception as e:
        st.error(f"Error loading dataset: {str(e)}")
        return None

def load_checkpoint():
    """Load previous annotations and checkpoint"""
    annotations = []
    current_index = 0
    
    # Load annotations
    if os.path.exists(ANNOTATIONS_FILE):
        with open(ANNOTATIONS_FILE, 'r') as f:
            for line in f:
                if line.strip():
                    annotations.append(json.loads(line))
    
    # Load checkpoint
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            checkpoint = json.load(f)
            current_index = checkpoint.get('current_index', 0)
    
    return annotations, current_index

def save_annotation(text, label):
    """Save a single annotation"""
    annotation = {
        'text': text,
        'label': label,
        'index': st.session_state.current_index
    }
    
    # Append to annotations list
    st.session_state.annotations.append(annotation)
    
    # Append to file
    with open(ANNOTATIONS_FILE, 'a') as f:
        f.write(json.dumps(annotation) + '\n')
    
    # Save checkpoint
    st.session_state.current_index += 1
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump({'current_index': st.session_state.current_index}, f)

def export_to_hf_format():
    """Export annotations to a format ready for Hugging Face"""
    if not st.session_state.annotations:
        return None
    
    df = pd.DataFrame(st.session_state.annotations)
    return df

# Page config
st.set_page_config(page_title="Dataset Annotation Tool", layout="wide")

# Title
st.title("📝 Dataset Annotation Tool")

# Load dataset on first run
if not st.session_state.loaded:
    st.session_state.dataset = load_hf_dataset()
    if st.session_state.dataset is not None:
        annotations, current_index = load_checkpoint()
        st.session_state.annotations = annotations
        st.session_state.current_index = current_index
        st.session_state.loaded = True

# Sidebar with statistics
with st.sidebar:
    st.header("📊 Progress")
    if st.session_state.dataset is not None:
        total = len(st.session_state.dataset)
        annotated = st.session_state.current_index
        st.metric("Total items", total)
        st.metric("Annotated", annotated)
        st.metric("Remaining", total - annotated)
        st.progress(annotated / total if total > 0 else 0)
        
        st.divider()
        
        # Export section
        st.header("💾 Export")
        if st.button("Export Annotations"):
            df = export_to_hf_format()
            if df is not None:
                # Save as CSV
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name="annotations.csv",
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
if st.session_state.dataset is None:
    st.error("Failed to load dataset. Please check your connection and try again.")
    if st.button("Retry"):
        st.session_state.loaded = False
        st.rerun()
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
                save_annotation(current_text, "yes")
                st.rerun()
            
            if st.button("❌ No", key="no", use_container_width=True):
                save_annotation(current_text, "no")
                st.rerun()
            
            st.divider()
            
            # Skip button
            if st.button("⏭️ Skip", key="skip", use_container_width=True):
                st.session_state.current_index += 1
                with open(CHECKPOINT_FILE, 'w') as f:
                    json.dump({'current_index': st.session_state.current_index}, f)
                st.rerun()
        
        # Keyboard shortcuts hint
        st.caption("💡 Tip: Use the buttons to annotate each text item")

# Footer
st.divider()
st.caption("Dataset Annotation Tool - Built with Streamlit")
