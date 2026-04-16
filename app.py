import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from recommender import MovieRecommender

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

st.title("🎬 AI-Powered Movie Recommendation System")

@st.cache_resource
def load_recommender():
    try:
        return MovieRecommender()
    except FileNotFoundError:
        return None

recommender = load_recommender()

if recommender is None:
    st.error("Dataset not found! Please run `python data_loader.py` in your terminal to download the MovieLens dataset.")
else:
    st.sidebar.header("Recommendation Settings")
    
    # Selection Mode
    mode = st.sidebar.radio(
        "Choose Recommendation Type",
        ("Content-Based (Similar Movies)", "Collaborative (For You)", "Hybrid (Combined)", "Data Visualization")
    )
    
    if mode == "Content-Based (Similar Movies)":
        st.subheader("Find Movies Similar to Your Favorites")
        movie_list = recommender.movies_df['title'].tolist()
        selected_movie = st.selectbox("Select a movie you like:", movie_list)
        
        if st.button("Get Recommendations"):
            with st.spinner("Finding similar movies..."):
                recommendations = recommender.get_content_recommendations(selected_movie)
                if not recommendations.empty:
                    st.dataframe(recommendations, use_container_width=True)
                else:
                    st.warning("No recommendations found.")
                    
    elif mode == "Collaborative (For You)":
        st.subheader("Get Personalized Recommendations")
        user_list = recommender.ratings_df['userId'].unique().tolist()
        selected_user = st.selectbox("Select User ID:", user_list)
        
        if st.button("Get Recommendations"):
            with st.spinner("Analyzing your preferences..."):
                recommendations = recommender.get_collaborative_recommendations(selected_user)
                if not recommendations.empty:
                    st.dataframe(recommendations, use_container_width=True)
                else:
                    st.warning("No recommendations found.")
                    
    elif mode == "Hybrid (Combined)":
        st.subheader("Hybrid Recommendations")
        st.write("Find movies similar to your selection, tailored to your personal taste.")
        
        col1, col2 = st.columns(2)
        with col1:
            user_list = recommender.ratings_df['userId'].unique().tolist()
            selected_user = st.selectbox("Select User ID:", user_list)
        with col2:
            movie_list = recommender.movies_df['title'].tolist()
            selected_movie = st.selectbox("Select a movie you like:", movie_list)
            
        if st.button("Get Hybrid Recommendations"):
            with st.spinner("Generating hybrid recommendations..."):
                recommendations = recommender.get_hybrid_recommendations(selected_user, selected_movie)
                if not recommendations.empty:
                    st.dataframe(recommendations, use_container_width=True)
                else:
                    st.warning("No recommendations found.")
                    
    elif mode == "Data Visualization":
        st.subheader("Dataset Insights")
        st.write("Overview of the MovieLens dataset.")
        
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total Movies", len(recommender.movies_df))
        with col2:
            st.metric("Total Ratings", len(recommender.ratings_df))
            
        st.write("### Ratings Distribution")
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.countplot(data=recommender.ratings_df, x='rating', palette='viridis', ax=ax)
        ax.set_title('Distribution of Movie Ratings')
        st.pyplot(fig)

    st.sidebar.markdown("---")
    st.sidebar.info("Dataset: MovieLens 100K")
