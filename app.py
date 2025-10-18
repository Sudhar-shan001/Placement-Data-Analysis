# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
import base64
from datetime import datetime

# Report generation
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

# ML imports
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_curve, auc, precision_recall_curve
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Streamlit page setup
st.set_page_config(page_title="Advanced Placement Data Analysis", layout="wide", page_icon="📊")
st.title("📊 Advanced Placement Data Analysis App")

# Add custom CSS for better styling
st.markdown("""
<style>
    .main-header {font-size: 3rem; color: #1f77b4;}
    .section-header {color: #1f77b4; border-bottom: 2px solid #1f77b4; padding-bottom: 0.3rem;}
    .metric-card {background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);}
    .stDownloadButton button {background-color: #1f77b4; color: white;}
</style>
""", unsafe_allow_html=True)

# Generate sample data if no file is uploaded
def generate_sample_data():
    np.random.seed(42)
    n_samples = 200
    
    data = {
        'gender': np.random.choice(['M', 'F'], n_samples),
        'ssc_p': np.round(np.random.normal(65, 10, n_samples), 2),
        'ssc_b': np.random.choice(['Central', 'Others'], n_samples),
        'hsc_p': np.round(np.random.normal(65, 10, n_samples), 2),
        'hsc_b': np.random.choice(['Central', 'Others'], n_samples),
        'hsc_s': np.random.choice(['Commerce', 'Science', 'Arts'], n_samples),
        'degree_p': np.round(np.random.normal(65, 10, n_samples), 2),
        'degree_t': np.random.choice(['Sci&Tech', 'Comm&Mgmt', 'Others'], n_samples),
        'workex': np.random.choice(['Yes', 'No'], n_samples),
        'etest_p': np.round(np.random.normal(65, 10, n_samples), 2),
        'specialisation': np.random.choice(['Mkt&HR', 'Mkt&Fin'], n_samples),
        'mba_p': np.round(np.random.normal(65, 5, n_samples), 2),
    }
    
    # Create status based on probabilities
    status_prob = 1 / (1 + np.exp(-(
        0.1 * (data['ssc_p'] - 60) + 
        0.1 * (data['hsc_p'] - 60) + 
        0.1 * (data['degree_p'] - 60) + 
        0.2 * (data['mba_p'] - 60) +
        (np.where(data['workex'] == 'Yes', 0.5, 0)) +
        (np.where(data['gender'] == 'M', 0.1, 0))
    )))
    
    data['status'] = np.where(status_prob > 0.6, 'Placed', 'Not Placed')
    
    # Create salary for placed students
    salary = np.round(np.random.normal(300000, 100000, n_samples), -3)
    data['salary'] = np.where(data['status'] == 'Placed', salary, np.nan)
    
    return pd.DataFrame(data)

# Session state initialization
if 'df' not in st.session_state:
    st.session_state.df = None
if 'filtered_df' not in st.session_state:
    st.session_state.filtered_df = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'model_performance' not in st.session_state:
    st.session_state.model_performance = None

# File uploader with option to use sample data
uploaded_file = st.file_uploader("Upload Placement Dataset (CSV)", type=["csv"])
use_sample_data = st.checkbox("Use sample data for demonstration")

if uploaded_file is not None or use_sample_data:
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            df.columns = df.columns.str.strip()  # Clean column names
            
            # Handle salary column if it exists
            if "salary" in df.columns:
                df["salary"] = (
                    df["salary"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
                ).replace("", np.nan).astype(float)
                
            # Additional common column cleaning
            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].str.strip()
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            df = generate_sample_data()
    else:
        df = generate_sample_data()
        st.info("Using sample data for demonstration. Upload a CSV file to use your own data.")
    
    if df is not None:
        # Sidebar filters and options
        st.sidebar.header("🔍 Filters & Options")
        
        # Data preprocessing options
        st.sidebar.subheader("Data Preprocessing")
        handle_missing = st.sidebar.selectbox("Handle Missing Values", 
                                             ["Keep as is", "Drop rows", "Impute with mean/mode"])
        
        # Advanced filters
        st.sidebar.subheader("Advanced Filters")
        
        # Dynamic filter creation based on column types
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        filters = {}
        for col in categorical_cols:
            if df[col].nunique() < 20:  # Avoid filters for high cardinality columns
                options = st.sidebar.multiselect(f"{col}", options=df[col].unique())
                if options:
                    filters[col] = options
                    
        for col in numerical_cols:
            if df[col].nunique() > 5:  # Only create sliders for truly numerical data
                min_val = float(df[col].min())
                max_val = float(df[col].max())
                selected_range = st.sidebar.slider(
                    f"{col} Range", 
                    min_val, max_val, (min_val, max_val)
                )
                filters[col] = selected_range
        
        # Apply filters
        filtered_df = df.copy()
        for col, value in filters.items():
            if col in categorical_cols:
                filtered_df = filtered_df[filtered_df[col].isin(value)]
            elif col in numerical_cols:
                filtered_df = filtered_df[(filtered_df[col] >= value[0]) & (filtered_df[col] <= value[1])]
                
        # Handle missing values based on user selection
        if handle_missing == "Drop rows":
            filtered_df = filtered_df.dropna()
        elif handle_missing == "Impute with mean/mode":
            for col in filtered_df.columns:
                if filtered_df[col].dtype in ['int64', 'float64']:
                    filtered_df[col].fillna(filtered_df[col].mean(), inplace=True)
                else:
                    filtered_df[col].fillna(filtered_df[col].mode()[0] if not filtered_df[col].mode().empty else "Unknown", inplace=True)
        
        st.session_state.filtered_df = filtered_df
        
        # Dataset preview with expandable sections
        st.subheader("📄 Dataset Overview")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Records", len(filtered_df))
        with col2:
            st.metric("Number of Features", len(filtered_df.columns))
        with col3:
            missing_values = filtered_df.isnull().sum().sum()
            st.metric("Missing Values", missing_values)
            
        # Expander for data preview
        with st.expander("Data Preview", expanded=True):
            st.dataframe(filtered_df.head(10))
            
        # Expander for data types and missing values
        with st.expander("Data Structure"):
            col1, col2 = st.columns(2)
            with col1:
                st.write("**Data Types**")
                dtypes_df = filtered_df.dtypes.reset_index()
                dtypes_df.columns = ['Column', 'Data Type']
                st.dataframe(dtypes_df)
            with col2:
                st.write("**Missing Values**")
                missing_df = filtered_df.isnull().sum().reset_index()
                missing_df.columns = ['Column', 'Missing Count']
                st.dataframe(missing_df)
        
        # KPIs in a more visually appealing way
        st.subheader("📈 Key Performance Indicators")
        kpi_cols = st.columns(4)
        
        if "status" in filtered_df.columns:
            placed = (filtered_df["status"] == "Placed").sum()
            total = len(filtered_df)
            rate = (placed / total * 100) if total > 0 else 0
            
            with kpi_cols[0]:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Placement Rate", f"{rate:.2f}%", f"{placed}/{total} students")
                st.markdown('</div>', unsafe_allow_html=True)
                
        if "salary" in filtered_df.columns and filtered_df['salary'].notna().any():
            with kpi_cols[1]:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Avg Salary", f"₹{filtered_df['salary'].mean():,.0f}")
                st.markdown('</div>', unsafe_allow_html=True)
                
            with kpi_cols[2]:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Median Salary", f"₹{filtered_df['salary'].median():,.0f}")
                st.markdown('</div>', unsafe_allow_html=True)
                
            with kpi_cols[3]:
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.metric("Max Salary", f"₹{filtered_df['salary'].max():,.0f}")
                st.markdown('</div>', unsafe_allow_html=True)
        
        # Manual EDA section instead of automated profiling
        st.subheader("🧾 Exploratory Data Analysis")
        
        with st.expander("Descriptive Statistics"):
            st.dataframe(filtered_df.describe())
        
        with st.expander("Value Counts for Categorical Variables"):
            cat_col = st.selectbox("Select categorical variable", 
                                  options=categorical_cols if categorical_cols else [])
            if cat_col:
                st.dataframe(filtered_df[cat_col].value_counts())
        
        # Advanced Visualizations with tabs
        st.subheader("📊 Advanced Visualizations")
        viz_tabs = st.tabs(["Distribution", "Relationships", "Composition", "Comparison"])
        
        with viz_tabs[0]:
            # Distribution plots
            dist_col = st.selectbox("Select variable for distribution", 
                                   options=[col for col in filtered_df.columns if col != 'salary'], 
                                   key="dist_col")
            
            if filtered_df[dist_col].dtype in ['int64', 'float64']:
                fig, ax = plt.subplots(1, 2, figsize=(12, 4))
                sns.histplot(filtered_df[dist_col], kde=True, ax=ax[0])
                ax[0].set_title(f"Distribution of {dist_col}")
                sns.boxplot(x=filtered_df[dist_col], ax=ax[1])
                ax[1].set_title(f"Boxplot of {dist_col}")
                st.pyplot(fig)
            else:
                fig, ax = plt.subplots(figsize=(10, 6))
                filtered_df[dist_col].value_counts().plot(kind='bar', ax=ax)
                ax.set_title(f"Distribution of {dist_col}")
                plt.xticks(rotation=45)
                st.pyplot(fig)
                
        with viz_tabs[1]:
            # Relationship plots
            col1, col2 = st.columns(2)
            with col1:
                x_var = st.selectbox("X variable", options=filtered_df.columns, key="x_var")
            with col2:
                y_var = st.selectbox("Y variable", options=filtered_df.columns, key="y_var")
                
            if x_var and y_var:
                fig, ax = plt.subplots(figsize=(10, 6))
                if filtered_df[x_var].dtype in ['int64', 'float64'] and filtered_df[y_var].dtype in ['int64', 'float64']:
                    sns.scatterplot(data=filtered_df, x=x_var, y=y_var, hue="status" if "status" in filtered_df.columns else None, ax=ax)
                    ax.set_title(f"Relationship between {x_var} and {y_var}")
                elif filtered_df[x_var].dtype not in ['int64', 'float64'] and filtered_df[y_var].dtype in ['int64', 'float64']:
                    sns.boxplot(data=filtered_df, x=x_var, y=y_var, ax=ax)
                    ax.set_title(f"{y_var} by {x_var}")
                    plt.xticks(rotation=45)
                elif filtered_df[x_var].dtype in ['int64', 'float64'] and filtered_df[y_var].dtype not in ['int64', 'float64']:
                    sns.boxplot(data=filtered_df, x=y_var, y=x_var, ax=ax)
                    ax.set_title(f"{x_var} by {y_var}")
                    plt.xticks(rotation=45)
                else:
                    crosstab = pd.crosstab(filtered_df[x_var], filtered_df[y_var])
                    sns.heatmap(crosstab, annot=True, fmt='d', cmap='YlOrBr', ax=ax)
                    ax.set_title(f"Relationship between {x_var} and {y_var}")
                st.pyplot(fig)
        
        with viz_tabs[2]:
            # Composition plots
            comp_var = st.selectbox("Select variable for composition", 
                                   options=categorical_cols if categorical_cols else filtered_df.columns,
                                   key="comp_var")
            if comp_var:
                fig, ax = plt.subplots(figsize=(10, 6))
                if "status" in filtered_df.columns:
                    cross_tab = pd.crosstab(filtered_df[comp_var], filtered_df['status'])
                    cross_tab.plot(kind='bar', stacked=True, ax=ax)
                    ax.set_title(f"Placement Status by {comp_var}")
                else:
                    filtered_df[comp_var].value_counts().plot(kind='pie', autopct='%1.1f%%', ax=ax)
                    ax.set_title(f"Composition of {comp_var}")
                st.pyplot(fig)
                
        with viz_tabs[3]:
            # Comparison plots
            comp_by = st.selectbox("Compare by", 
                                  options=categorical_cols if categorical_cols else [col for col in filtered_df.columns if filtered_df[col].nunique() < 10],
                                  key="comp_by")
            num_var = st.selectbox("Numeric variable", 
                                  options=numerical_cols if numerical_cols else [col for col in filtered_df.columns if filtered_df[col].dtype in ['int64', 'float64']],
                                  key="num_var")
            
            if comp_by and num_var:
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.boxplot(data=filtered_df, x=comp_by, y=num_var, ax=ax)
                ax.set_title(f"Comparison of {num_var} by {comp_by}")
                plt.xticks(rotation=45)
                st.pyplot(fig)
        
        # Correlation heatmap with options
        st.subheader("🔥 Advanced Correlation Analysis")
        corr_cols = st.multiselect("Select columns for correlation", 
                                  options=numerical_cols, 
                                  default=numerical_cols[:5] if len(numerical_cols) > 5 else numerical_cols)
        
        if len(corr_cols) >= 2:
            corr_method = st.radio("Correlation method", 
                                  ["pearson", "spearman", "kendall"], 
                                  horizontal=True)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            correlation_matrix = filtered_df[corr_cols].corr(method=corr_method)
            mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
            sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", center=0, 
                       square=True, mask=mask, ax=ax, fmt=".2f")
            ax.set_title(f"Correlation Matrix ({corr_method})")
            st.pyplot(fig)
            
            # Highlight strong correlations
            strong_corr = []
            for i in range(len(correlation_matrix.columns)):
                for j in range(i+1, len(correlation_matrix.columns)):
                    if abs(correlation_matrix.iloc[i, j]) > 0.7:
                        strong_corr.append({
                            'Feature 1': correlation_matrix.columns[i],
                            'Feature 2': correlation_matrix.columns[j],
                            'Correlation': correlation_matrix.iloc[i, j]
                        })
            
            if strong_corr:
                st.write("**Strong Correlations (|r| > 0.7)**")
                st.dataframe(pd.DataFrame(strong_corr))
        else:
            st.info("Select at least 2 numeric columns for correlation analysis.")
        
        # Advanced Pivot Table
        st.subheader("📌 Advanced Pivot Table Analysis")
        pivot_col1, pivot_col2, pivot_col3 = st.columns(3)
        
        with pivot_col1:
            pivot_rows = st.multiselect("Rows", options=filtered_df.columns, default=[])
        with pivot_col2:
            pivot_cols = st.multiselect("Columns", options=filtered_df.columns, default=[])
        with pivot_col3:
            pivot_vals = st.multiselect("Values", options=numerical_cols, default=[])
            pivot_agg = st.selectbox("Aggregation", 
                                    ["mean", "sum", "count", "min", "max", "std"])
        
        if pivot_rows and pivot_vals:
            try:
                pivot = pd.pivot_table(filtered_df, 
                                      index=pivot_rows, 
                                      columns=pivot_cols if pivot_cols else None, 
                                      values=pivot_vals, 
                                      aggfunc=pivot_agg,
                                      fill_value=0,
                                      margins=True)
                st.dataframe(pivot.style.background_gradient(cmap='YlOrBr'))
                
                # Heatmap visualization for pivot table
                if len(pivot_rows) == 1 and pivot_cols and len(pivot_vals) == 1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    pivot_plot = pivot.drop('All', errors='ignore').drop('All', axis=1, errors='ignore')
                    sns.heatmap(pivot_plot, annot=True, fmt=".1f", cmap="YlOrBr", ax=ax)
                    ax.set_title(f"{pivot_agg.title()} of {pivot_vals[0]} by {pivot_rows[0]} and {pivot_cols[0]}")
                    st.pyplot(fig)
            except Exception as e:
                st.error(f"Could not create pivot table: {str(e)}")
        
        # ML Prediction with multiple algorithms
        st.subheader("🤖 Advanced Placement Prediction")
        
        if "status" in filtered_df.columns:
            ml_tabs = st.tabs(["Model Training", "Feature Importance", "Model Evaluation", "Predict New Data"])
            
            with ml_tabs[0]:
                # Prepare data for ML
                ml_df = filtered_df.copy().dropna()
                
                if len(ml_df) < 20:
                    st.warning("Not enough data for machine learning after filtering. Using full dataset.")
                    ml_df = df.copy().dropna()
                
                X = ml_df.drop(columns=["status"])
                y = ml_df["status"]
                
                # Identify categorical and numerical features
                categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
                numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
                
                # Preprocessing pipelines
                numerical_transformer = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='mean')),
                    ('scaler', StandardScaler())
                ])
                
                categorical_transformer = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('onehot', OneHotEncoder(handle_unknown='ignore'))
                ])
                
                preprocessor = ColumnTransformer(
                    transformers=[
                        ('num', numerical_transformer, numerical_features),
                        ('cat', categorical_transformer, categorical_features)
                    ])
                
                # Algorithm selection
                model_option = st.selectbox("Select Algorithm", 
                                          ["Logistic Regression", "Random Forest", "Gradient Boosting", "SVM"])
                
                if model_option == "Logistic Regression":
                    model = LogisticRegression(max_iter=1000, random_state=42)
                elif model_option == "Random Forest":
                    n_estimators = st.slider("Number of trees", 10, 200, 100)
                    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
                elif model_option == "Gradient Boosting":
                    n_estimators = st.slider("Number of trees", 10, 200, 100)
                    learning_rate = st.slider("Learning rate", 0.01, 1.0, 0.1)
                    model = GradientBoostingClassifier(n_estimators=n_estimators, 
                                                     learning_rate=learning_rate, 
                                                     random_state=42)
                else:  # SVM
                    kernel = st.selectbox("Kernel", ["linear", "rbf", "poly"])
                    model = SVC(kernel=kernel, probability=True, random_state=42)
                
                # Create pipeline
                pipeline = Pipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('classifier', model)
                ])
                
                # Train-test split
                test_size = st.slider("Test set size", 0.1, 0.5, 0.2)
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=42, stratify=y
                )
                
                if st.button("Train Model"):
                    with st.spinner("Training model..."):
                        pipeline.fit(X_train, y_train)
                        y_pred = pipeline.predict(X_test)
                        y_prob = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None
                        
                        # Calculate metrics
                        accuracy = accuracy_score(y_test, y_pred)
                        cm = confusion_matrix(y_test, y_pred)
                        cr = classification_report(y_test, y_pred)
                        
                        # Cross-validation
                        cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring='accuracy')
                        
                        # Store model and performance
                        st.session_state.model = pipeline
                        st.session_state.model_performance = {
                            'accuracy': accuracy,
                            'confusion_matrix': cm,
                            'classification_report': cr,
                            'cv_scores': cv_scores,
                            'y_test': y_test,
                            'y_pred': y_pred,
                            'y_prob': y_prob
                        }
                        
                        st.success("Model trained successfully!")
                        
                        # Display results
                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Accuracy", f"{accuracy:.3f}")
                            st.metric("Cross-val Accuracy", f"{cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
                        
                        with col2:
                            st.write("**Confusion Matrix**")
                            fig, ax = plt.subplots(figsize=(5, 4))
                            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                            ax.set_xlabel('Predicted')
                            ax.set_ylabel('Actual')
                            st.pyplot(fig)
                        
                        st.write("**Classification Report**")
                        st.text(cr)
            
            with ml_tabs[1]:
                if st.session_state.model is not None:
                    st.write("**Feature Importance**")
                    
                    # Get feature names after preprocessing
                    preprocessor = st.session_state.model.named_steps['preprocessor']
                    feature_names = numerical_features.copy()
                    
                    # Add categorical feature names
                    if categorical_features:
                        ohe = preprocessor.named_transformers_['cat'].named_steps['onehot']
                        cat_feature_names = ohe.get_feature_names_out(categorical_features)
                        feature_names.extend(cat_feature_names)
                    
                    # Get feature importance based on model type
                    classifier = st.session_state.model.named_steps['classifier']
                    
                    if hasattr(classifier, 'feature_importances_'):
                        importances = classifier.feature_importances_
                    elif hasattr(classifier, 'coef_'):
                        importances = np.abs(classifier.coef_[0])
                    else:
                        st.info("Feature importance not available for this model type.")
                        importances = None
                    
                    if importances is not None:
                        # Create feature importance dataframe
                        feat_imp = pd.DataFrame({
                            'feature': feature_names,
                            'importance': importances
                        }).sort_values('importance', ascending=False).head(15)
                        
                        # Plot feature importance
                        fig, ax = plt.subplots(figsize=(10, 6))
                        sns.barplot(x='importance', y='feature', data=feat_imp, ax=ax)
                        ax.set_title('Feature Importance')
                        st.pyplot(fig)
            
            with ml_tabs[2]:
                if st.session_state.model_performance is not None:
                    perf = st.session_state.model_performance
                    
                    # ROC Curve
                    if perf['y_prob'] is not None:
                        fpr, tpr, _ = roc_curve(perf['y_test'], perf['y_prob'], pos_label="Placed")
                        roc_auc = auc(fpr, tpr)
                        
                        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                        
                        # ROC curve
                        ax1.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
                        ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                        ax1.set_xlim([0.0, 1.0])
                        ax1.set_ylim([0.0, 1.05])
                        ax1.set_xlabel('False Positive Rate')
                        ax1.set_ylabel('True Positive Rate')
                        ax1.set_title('Receiver Operating Characteristic')
                        ax1.legend(loc="lower right")
                        
                        # Precision-Recall curve
                        precision, recall, _ = precision_recall_curve(perf['y_test'], perf['y_prob'], pos_label="Placed")
                        ax2.plot(recall, precision, color='blue', lw=2)
                        ax2.set_xlabel('Recall')
                        ax2.set_ylabel('Precision')
                        ax2.set_title('Precision-Recall Curve')
                        ax2.set_xlim([0.0, 1.0])
                        ax2.set_ylim([0.0, 1.05])
                        
                        st.pyplot(fig)
            
            with ml_tabs[3]:
                st.write("**Predict on New Data**")
                
                # Create input form for prediction
                input_data = {}
                col1, col2 = st.columns(2)
                
                for i, feature in enumerate(X.columns):
                    col = col1 if i % 2 == 0 else col2
                    with col:
                        if X[feature].dtype in ['int64', 'float64']:
                            input_data[feature] = st.number_input(
                                feature, 
                                value=float(X[feature].mean()) if not pd.isna(X[feature].mean()) else 0.0,
                                key=f"input_{feature}"
                            )
                        else:
                            options = X[feature].unique().tolist()
                            input_data[feature] = st.selectbox(
                                feature, 
                                options=options,
                                key=f"input_{feature}"
                            )
                
                if st.button("Predict"):
                    if st.session_state.model is not None:
                        try:
                            # Create input DataFrame
                            input_df = pd.DataFrame([input_data])
                            
                            # Make prediction
                            prediction = st.session_state.model.predict(input_df)
                            probability = st.session_state.model.predict_proba(input_df)
                            
                            st.success(f"Prediction: {prediction[0]}")
                            
                            # Show probabilities
                            classes = st.session_state.model.classes_
                            prob_df = pd.DataFrame({
                                'Class': classes,
                                'Probability': probability[0]
                            }).sort_values('Probability', ascending=False)
                            
                            fig, ax = plt.subplots(figsize=(8, 4))
                            sns.barplot(x='Probability', y='Class', data=prob_df, ax=ax)
                            ax.set_title('Prediction Probabilities')
                            for i, v in enumerate(prob_df['Probability']):
                                ax.text(v + 0.01, i, f'{v:.3f}', va='center')
                            st.pyplot(fig)
                            
                        except Exception as e:
                            st.error(f"Prediction error: {str(e)}")
                    else:
                        st.error("Please train a model first.")
        
        # Enhanced Export Options
        st.subheader("⬇️ Advanced Export Options")
        
        export_format = st.radio("Select export format", 
                                ["Excel", "PDF", "HTML"], 
                                horizontal=True)
        
        if export_format == "Excel":
            excel_buffer = BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                filtered_df.to_excel(writer, sheet_name="Filtered Dataset", index=False)
                filtered_df.describe(include="all").to_excel(writer, sheet_name="Summary Statistics")
                filtered_df.isnull().sum().to_frame("Missing Values").to_excel(writer, sheet_name="Missing Values")
                
                # Add correlation matrix
                if len(numerical_cols) >= 2:
                    corr_matrix = filtered_df[numerical_cols].corr()
                    corr_matrix.to_excel(writer, sheet_name="Correlation Matrix")
                
                # Add ML results if available
                if st.session_state.model_performance is not None:
                    perf = st.session_state.model_performance
                    pd.DataFrame({
                        'Metric': ['Accuracy', 'CV Mean', 'CV Std'],
                        'Value': [perf['accuracy'], perf['cv_scores'].mean(), perf['cv_scores'].std()]
                    }).to_excel(writer, sheet_name="Model Performance", index=False)
                    
                    pd.DataFrame(perf['confusion_matrix']).to_excel(
                        writer, sheet_name="Confusion Matrix", index=False
                    )
            
            st.download_button(
                "Download Excel Report", 
                data=excel_buffer.getvalue(), 
                file_name="placement_analysis_report.xlsx", 
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            )
        
        elif export_format == "PDF":
            def create_pdf_report(dataframe, model_performance=None):
                buf = BytesIO()
                doc = SimpleDocTemplate(buf, pagesize=A4)
                styles = getSampleStyleSheet()
                
                # Create custom styles
                title_style = ParagraphStyle(
                    'CustomTitle',
                    parent=styles['Title'],
                    fontSize=16,
                    spaceAfter=30,
                )
                
                heading_style = ParagraphStyle(
                    'CustomHeading',
                    parent=styles['Heading2'],
                    fontSize=14,
                    spaceAfter=12,
                )
                
                # Build story
                story = []
                
                # Title
                story.append(Paragraph("Placement Analysis Report", title_style))
                story.append(Paragraph(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
                story.append(Spacer(1, 20))
                
                # Dataset overview
                story.append(Paragraph("Dataset Overview", heading_style))
                overview_data = [
                    ['Total Records', len(dataframe)],
                    ['Number of Features', len(dataframe.columns)],
                    ['Missing Values', dataframe.isnull().sum().sum()]
                ]
                overview_table = Table(overview_data, colWidths=[200, 100])
                overview_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                story.append(overview_table)
                story.append(Spacer(1, 20))
                
                # Missing values
                story.append(Paragraph("Missing Values by Column", heading_style))
                missing_data = dataframe.isnull().sum().reset_index()
                missing_data.columns = ["Column", "Missing Count"]
                missing_table = Table([missing_data.columns.tolist()] + missing_data.values.tolist())
                missing_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 8),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.black)
                ]))
                story.append(missing_table)
                
                # Add model performance if available
                if model_performance is not None:
                    story.append(Spacer(1, 20))
                    story.append(Paragraph("Model Performance", heading_style))
                    perf_data = [
                        ['Accuracy', f"{model_performance['accuracy']:.3f}"],
                        ['CV Mean Accuracy', f"{model_performance['cv_scores'].mean():.3f}"],
                        ['CV Std Accuracy', f"{model_performance['cv_scores'].std():.3f}"]
                    ]
                    perf_table = Table(perf_data, colWidths=[200, 100])
                    perf_table.setStyle(TableStyle([
                        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
                        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                        ('FONTSIZE', (0, 0), (-1, -1), 10),
                        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                        ('GRID', (0, 0), (-1, -1), 1, colors.black)
                    ]))
                    story.append(perf_table)
                
                doc.build(story)
                buf.seek(0)
                return buf
            
            pdf_buf = create_pdf_report(filtered_df, st.session_state.model_performance)
            st.download_button(
                "Download PDF Report", 
                data=pdf_buf, 
                file_name="placement_analysis_report.pdf", 
                mime="application/pdf"
            )
        
        else:  # HTML export
            html = filtered_df._repr_html_()
            st.download_button(
                "Download HTML Report", 
                data=html, 
                file_name="placement_analysis_report.html", 
                mime="text/html"
            )

else:
    st.info("👆 Upload a CSV file to start analysis or check the 'Use sample data' box for demonstration.")

# Add footer
st.markdown("---")
st.markdown("### 🚀 Advanced Placement Data Analysis App")
st.markdown("Created with Streamlit | Includes EDA, ML, and advanced visualization capabilities")

# Add installation instructions in sidebar
with st.sidebar:
    st.markdown("---")
    st.subheader("Installation Instructions")
    st.markdown("""
    For full functionality, install required packages:
    ```
    pip install streamlit pandas numpy matplotlib seaborn scikit-learn reportlab openpyxl Jinja2
    ```
    """)