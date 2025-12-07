import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="NIDS Dataset Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem;
        font-weight: bold;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.5rem 2rem;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🛡️ Network Intrusion Detection Dataset Analyzer</h1>', unsafe_allow_html=True)

# Generate synthetic dataset function
@st.cache_data
def generate_synthetic_nids_dataset(samples=5000, attack_ratio=0.3, random_seed=42):
    """Generate a realistic synthetic NIDS dataset"""
    np.random.seed(random_seed)
    
    # Define features based on real NIDS datasets
    n_features = 20  # Reduced for performance but enough for demo
    
    # Create synthetic data with meaningful patterns
    data = {}
    
    # Basic network features
    data['duration'] = np.random.exponential(100, samples)
    data['protocol_type'] = np.random.choice([0, 1, 2], samples, p=[0.5, 0.3, 0.2])  # 0=TCP, 1=UDP, 2=ICMP
    data['src_bytes'] = np.random.lognormal(6, 2, samples).astype(int)
    data['dst_bytes'] = np.random.lognormal(6, 2, samples).astype(int)
    data['count'] = np.random.poisson(50, samples)
    data['srv_count'] = np.random.poisson(30, samples)
    data['serror_rate'] = np.random.beta(1, 10, samples)
    data['srv_serror_rate'] = np.random.beta(1, 10, samples)
    data['rerror_rate'] = np.random.beta(1, 20, samples)
    data['srv_rerror_rate'] = np.random.beta(1, 20, samples)
    data['same_srv_rate'] = np.random.beta(5, 1, samples)
    data['diff_srv_rate'] = np.random.beta(1, 5, samples)
    data['dst_host_count'] = np.random.poisson(100, samples)
    data['dst_host_srv_count'] = np.random.poisson(50, samples)
    data['dst_host_same_src_port_rate'] = np.random.beta(3, 3, samples)
    data['dst_host_serror_rate'] = np.random.beta(1, 15, samples)
    data['dst_host_srv_serror_rate'] = np.random.beta(1, 15, samples)
    data['dst_host_rerror_rate'] = np.random.beta(1, 25, samples)
    data['dst_host_srv_rerror_rate'] = np.random.beta(1, 25, samples)
    
    # Create attack patterns
    n_attacks = int(samples * attack_ratio)
    attack_indices = np.random.choice(samples, n_attacks, replace=False)
    
    # Initialize labels
    labels = np.zeros(samples)  # 0 = normal
    attack_types = ['Normal'] * samples
    
    # Define attack patterns for different attack types
    n_dos = n_attacks // 3
    n_probe = n_attacks // 3
    n_bruteforce = n_attacks - n_dos - n_probe
    
    # DoS attack patterns
    dos_indices = attack_indices[:n_dos]
    labels[dos_indices] = 1
    for idx in dos_indices:
        attack_types[idx] = 'DoS'
        # DoS characteristics
        data['src_bytes'][idx] = np.random.lognormal(12, 1, 1).astype(int)[0]
        data['dst_bytes'][idx] = np.random.lognormal(1, 0.5, 1).astype(int)[0]
        data['serror_rate'][idx] = np.random.beta(8, 1, 1)[0]
        data['count'][idx] = np.random.poisson(500, 1)[0]
    
    # Probe attack patterns
    probe_indices = attack_indices[n_dos:n_dos+n_probe]
    labels[probe_indices] = 2
    for idx in probe_indices:
        attack_types[idx] = 'Probe'
        # Probe characteristics
        data['dst_host_count'][idx] = np.random.poisson(300, 1)[0]
        data['dst_host_srv_count'][idx] = np.random.poisson(200, 1)[0]
        data['diff_srv_rate'][idx] = np.random.beta(8, 1, 1)[0]
    
    # Brute force attack patterns
    brute_indices = attack_indices[n_dos+n_probe:]
    labels[brute_indices] = 3
    for idx in brute_indices:
        attack_types[idx] = 'BruteForce'
        # Brute force characteristics
        data['srv_count'][idx] = np.random.poisson(200, 1)[0]
        data['same_srv_rate'][idx] = np.random.beta(8, 1, 1)[0]
        data['dst_host_same_src_port_rate'][idx] = np.random.beta(8, 1, 1)[0]
    
    # Add some noise
    for feature in data:
        if feature not in ['protocol_type']:
            noise = np.random.normal(0, 0.1, samples)
            data[feature] = data[feature] * (1 + noise)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    df['label'] = labels
    df['attack_type'] = attack_types
    
    # Map labels to readable names
    label_map = {0: 'Normal', 1: 'DoS', 2: 'Probe', 3: 'BruteForce'}
    df['label_name'] = df['label'].map(label_map)
    
    return df

# Sidebar
st.sidebar.image("https://img.icons8.com/color/96/000000/security-shield.png", width=80)
st.sidebar.title("Navigation")

page = st.sidebar.radio("Select Page:", [
    "🏠 Home", 
    "📊 Dataset Explorer", 
    "🔍 Feature Analysis", 
    "🤖 ML Training", 
    "📈 Visualizations",
    "⚙️ Settings"
])

# Settings in sidebar
st.sidebar.markdown("---")
st.sidebar.header("Dataset Settings")

dataset_size = st.sidebar.slider("Sample Size:", 1000, 10000, 5000, 500)
attack_ratio = st.sidebar.slider("Attack Ratio:", 0.1, 0.5, 0.3, 0.05)

# Generate dataset
df = generate_synthetic_nids_dataset(samples=dataset_size, attack_ratio=attack_ratio)

# Home Page
if page == "🏠 Home":
    st.markdown("## Welcome to NIDS Dataset Analyzer!")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        ### About This Tool
        
        This interactive application helps you analyze Network Intrusion Detection System (NIDS) datasets
        with a focus on the **HIKARI-2021** dataset characteristics.
        
        ### Key Features:
        
        📊 **Dataset Explorer** - View and understand your dataset structure  
        🔍 **Feature Analysis** - Analyze feature distributions and correlations  
        🤖 **ML Training** - Train and evaluate machine learning models  
        📈 **Visualizations** - Interactive charts and graphs  
        ⚙️ **Custom Settings** - Adjust dataset parameters
        
        ### HIKARI-2021 Dataset Highlights:
        - Focus on encrypted HTTPS/TLS traffic
        - Realistic background traffic patterns
        - Multiple attack types (DoS, Probe, BruteForce)
        - 20+ network traffic features
        """)
    
    with col2:
        st.markdown("""
        ### Quick Stats
        
        **Current Dataset:**
        """)
        
        normal_count = (df['label'] == 0).sum()
        attack_count = len(df) - normal_count
        
        st.metric("Total Samples", len(df))
        st.metric("Normal Traffic", normal_count)
        st.metric("Attack Traffic", attack_count)
        
        st.markdown("---")
        st.markdown("""
        ### Attack Distribution
        """)
        
        attack_dist = df['attack_type'].value_counts()
        for attack, count in attack_dist.items():
            st.progress(count/len(df), text=f"{attack}: {count} ({count/len(df)*100:.1f}%)")
    
    # Quick preview
    st.markdown("### Dataset Preview")
    with st.expander("View First 10 Rows"):
        st.dataframe(df.head(10), use_container_width=True)

# Dataset Explorer Page
elif page == "📊 Dataset Explorer":
    st.markdown("## 📊 Dataset Explorer")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Rows", len(df))
    with col2:
        st.metric("Total Columns", len(df.columns))
    with col3:
        st.metric("Attack Ratio", f"{attack_ratio*100:.1f}%")
    
    # Data preview
    st.markdown("### Data Preview")
    preview_cols = st.columns([3, 1])
    
    with preview_cols[0]:
        rows_to_show = st.slider("Rows to display:", 5, 100, 10, 5)
        st.dataframe(df.head(rows_to_show), use_container_width=True)
    
    with preview_cols[1]:
        st.markdown("**Column Types:**")
        for col in df.columns:
            dtype = str(df[col].dtype)
            if 'float' in dtype or 'int' in dtype:
                st.markdown(f"📊 {col}")
            else:
                st.markdown(f"📝 {col}")
    
    # Data statistics
    st.markdown("### Statistical Summary")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        selected_stats = st.multiselect(
            "Select columns for statistics:",
            numeric_cols,
            default=numeric_cols[:5]
        )
        
        if selected_stats:
            st.dataframe(df[selected_stats].describe().T.style.format("{:.2f}"), 
                        use_container_width=True)
    
    # Attack distribution
    st.markdown("### Attack Type Distribution")
    
    col1, col2 = st.columns(2)
    
    with col1:
        attack_counts = df['attack_type'].value_counts()
        fig = px.pie(values=attack_counts.values, 
                    names=attack_counts.index,
                    title="Attack Type Distribution",
                    color_discrete_sequence=px.colors.sequential.RdBu)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.bar(x=attack_counts.index, 
                    y=attack_counts.values,
                    title="Attack Count by Type",
                    labels={'x': 'Attack Type', 'y': 'Count'},
                    color=attack_counts.values,
                    color_continuous_scale='Viridis')
        st.plotly_chart(fig, use_container_width=True)
    
    # Download option
    st.markdown("### Download Dataset")
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download as CSV",
        data=csv,
        file_name="nids_dataset.csv",
        mime="text/csv",
    )

# Feature Analysis Page
elif page == "🔍 Feature Analysis":
    st.markdown("## 🔍 Feature Analysis")
    
    # Select features to analyze
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if numeric_cols:
        col1, col2 = st.columns(2)
        
        with col1:
            x_feature = st.selectbox("Select X Feature:", numeric_cols)
        
        with col2:
            y_feature = st.selectbox("Select Y Feature:", 
                                     [c for c in numeric_cols if c != x_feature],
                                     index=min(1, len(numeric_cols)-1))
        
        # Scatter plot
        st.markdown(f"### Scatter Plot: {x_feature} vs {y_feature}")
        
        fig = px.scatter(df.sample(min(1000, len(df))), 
                        x=x_feature, 
                        y=y_feature,
                        color='attack_type',
                        title=f"{x_feature} vs {y_feature} by Attack Type",
                        opacity=0.7,
                        color_discrete_sequence=px.colors.qualitative.Set3)
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature distribution
        st.markdown(f"### Feature Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            feature_to_plot = st.selectbox("Select feature for distribution:", numeric_cols)
            
            fig = px.histogram(df, x=feature_to_plot, 
                              color='attack_type',
                              marginal='box',
                              title=f"Distribution of {feature_to_plot}",
                              nbins=50,
                              opacity=0.7)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Box plot
            fig = px.box(df, x='attack_type', y=feature_to_plot,
                        title=f"{feature_to_plot} by Attack Type",
                        color='attack_type',
                        color_discrete_sequence=px.colors.qualitative.Set3)
            st.plotly_chart(fig, use_container_width=True)
        
        # Correlation matrix
        st.markdown("### Correlation Matrix")
        
        if st.button("Calculate Correlations"):
            with st.spinner("Calculating correlations..."):
                # Select subset of features for performance
                corr_features = numeric_cols[:10]  # First 10 features
                corr_matrix = df[corr_features].corr()
                
                fig = go.Figure(data=go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns,
                    y=corr_matrix.columns,
                    colorscale='RdBu',
                    zmid=0,
                    text=corr_matrix.values.round(2),
                    texttemplate='%{text}',
                    textfont={"size": 10}
                ))
                
                fig.update_layout(
                    title="Feature Correlation Matrix",
                    width=800,
                    height=600
                )
                
                st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No numeric columns found in the dataset.")

# ML Training Page
elif page == "🤖 ML Training":
    st.markdown("## 🤖 Machine Learning Model Training")
    
    # Prepare data
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    features = [col for col in numeric_cols if col not in ['label']]
    
    if len(features) > 0:
        # Split data
        X = df[features]
        y = df['label']
        
        # Model settings
        st.markdown("### Model Configuration")
        
        col1, col2 = st.columns(2)
        
        with col1:
            test_size = st.slider("Test Set Size:", 0.1, 0.5, 0.2, 0.05)
            n_estimators = st.slider("Number of Trees:", 10, 200, 100, 10)
        
        with col2:
            max_depth = st.slider("Max Depth:", 3, 20, 10, 1)
            random_state = st.number_input("Random State:", 0, 100, 42)
        
        # Feature selection
        st.markdown("### Feature Selection")
        selected_features = st.multiselect(
            "Select features for training:",
            features,
            default=features[:min(10, len(features))]
        )
        
        if len(selected_features) >= 2:
            X_selected = X[selected_features]
            
            # Split the data
            X_train, X_test, y_train, y_test = train_test_split(
                X_selected, y, test_size=test_size, random_state=random_state, stratify=y
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model
            if st.button("🚀 Train Model", use_container_width=True):
                with st.spinner("Training model..."):
                    # Initialize model
                    model = RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        random_state=random_state,
                        n_jobs=-1
                    )
                    
                    # Train
                    model.fit(X_train_scaled, y_train)
                    
                    # Predictions
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)
                    
                    # Calculate metrics
                    accuracy = accuracy_score(y_test, y_pred)
                    
                    # Display results
                    st.markdown("### 📊 Model Performance")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Accuracy", f"{accuracy:.2%}")
                    with col2:
                        st.metric("Training Samples", len(X_train))
                    with col3:
                        st.metric("Test Samples", len(X_test))
                    with col4:
                        st.metric("Features Used", len(selected_features))
                    
                    # Confusion Matrix
                    st.markdown("### 🔍 Confusion Matrix")
                    cm = confusion_matrix(y_test, y_pred)
                    
                    fig = px.imshow(cm,
                                  labels=dict(x="Predicted", y="Actual", color="Count"),
                                  x=['Normal', 'DoS', 'Probe', 'BruteForce'],
                                  y=['Normal', 'DoS', 'Probe', 'BruteForce'],
                                  text_auto=True,
                                  color_continuous_scale='Blues')
                    fig.update_layout(title="Confusion Matrix")
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Feature Importance
                    st.markdown("### 🎯 Feature Importance")
                    
                    importance_df = pd.DataFrame({
                        'Feature': selected_features,
                        'Importance': model.feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    fig = px.bar(importance_df.head(10),
                               x='Importance',
                               y='Feature',
                               orientation='h',
                               title='Top 10 Important Features',
                               color='Importance',
                               color_continuous_scale='Viridis')
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # ROC Curves for multiclass
                    st.markdown("### 📈 ROC Curves")
                    
                    # One-vs-Rest ROC curves
                    from sklearn.preprocessing import label_binarize
                    from sklearn.metrics import roc_curve, auc
                    
                    y_test_bin = label_binarize(y_test, classes=[0, 1, 2, 3])
                    n_classes = y_test_bin.shape[1]
                    
                    fig = go.Figure()
                    
                    # Compute ROC curve and ROC area for each class
                    for i in range(n_classes):
                        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_pred_proba[:, i])
                        roc_auc = auc(fpr, tpr)
                        
                        fig.add_trace(go.Scatter(
                            x=fpr, y=tpr,
                            mode='lines',
                            name=f'Class {i} (AUC = {roc_auc:.2f})'
                        ))
                    
                    # Add diagonal line
                    fig.add_trace(go.Scatter(
                        x=[0, 1], y=[0, 1],
                        mode='lines',
                        name='Random',
                        line=dict(color='gray', dash='dash')
                    ))
                    
      
