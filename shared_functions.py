import chromadb
from chromadb.utils import embedding_functions
import json
import re
import numpy as np
from typing import List, Dict, Any, Optional

# Initialize ChromaDB client
client = chromadb.Client()


def load_food_data(file_path: str) -> List[Dict]:
    """Load food data from JSON file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            food_data = json.load(file)
        
        # Ensure each item has required fields and normalize the structure
        for i, item in enumerate(food_data):
            # Normalize food_id to string
            if 'FOOD_ID' not in item:
                item['FOOD_ID'] = str(i + 1)
            else:
                item['FOOD_ID'] = str(item['FOOD_ID'])
            
            # Ensure required fields exist
            if 'FOOD_NAME' not in item:
                item['FOOD_NAME'] = "Unknown"
            if 'FOOD_SERVING_SIZE' not in item:
                item['FOOD_SERVING_SIZE'] = "Unknown"
            if 'ENERGY (KCAL)' not in item:
                item['ENERGY (KCAL)'] = -1
            if 'ENERGY (KJ)' not in item:
                item['ENERGY (KJ)'] = item['ENERGY (KJ)']*4.184
   
        print(f"Successfully loaded {len(food_data)} food items from {file_path}")
        return food_data
        
    except Exception as e:
        print(f"Error loading food data: {e}")
        return []
    

def create_similarity_search_collection(collection_name: str, collection_metadata: dict = {}):
    """Create ChromaDB collection with sentence transformer embeddings"""
    try:
        # Try to delete existing collection to start fresh
        client.delete_collection(collection_name)
    except:
        pass
    
    # Create embedding function
    sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    
    # Create new collection
    return client.create_collection(
        name=collection_name,
        metadata=collection_metadata,
        configuration={
            "hnsw": {"space": "cosine"},
            "embedding_function": sentence_transformer_ef
        }
    )


def populate_similarity_collection(collection, food_items: List[Dict]):
    """Populate collection with food data and generate embeddings"""
    documents = []
    metadatas = []
    ids = []
    
    # Create unique IDs to avoid duplicates
    used_ids = set()
    
    for i, food in enumerate(food_items):
        # Create comprehensive text for embedding using rich JSON structure
        text = f"Name: {food['FOOD_NAME']}. "
        text += f"Food Serving Size: {food.get('FOOD_SERVING_SIZE', "Unknown")}. "
        text += f"Calories per Serving: {food.get('ENERGY (KCAL)', -1)}. "
        
        # Generate unique ID to avoid duplicates
        base_id = str(food.get('FOOD_ID', i))
        unique_id = base_id
        counter = 1
        while unique_id in used_ids:
            unique_id = f"{base_id}_{counter}"
            counter += 1
        used_ids.add(unique_id)

        documents.append(text)
        ids.append(unique_id)
        metadatas.append({
            "name": str(food["FOOD_NAME"]),
            "food_serving_size": str(food["FOOD_SERVING_SIZE"]),
            "calories_per_serving": str(food["ENERGY (KCAL)"]),
        })

    # Add all data to collection
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
    print(f"Added {len(food_items)} food items to collection")


def perform_similarity_search(collection, query: str, n_results: int = 5) -> List[Dict]:
    """Perform similarity search and return formatted results"""
    try:
        results = collection.query(
            query_texts=[query],
            n_results=n_results
        )
        
        if not results or not results['ids'] or len(results['ids'][0]) == 0:
            return []
        
        formatted_results = []
        for i in range(len(results['ids'][0])):
            # Calculate similarity score (1 - distance)
            similarity_score = 1 - results['distances'][0][i]
            
            result = {
                'food_id': results['ids'][0][i],
                'food_name': results['metadatas'][0][i]['name'],
                'food_serving_size': results['metadatas'][0][i]['food_serving_size'],
                'calories_per_serving': results['metadatas'][0][i]['calories_per_serving'],
                'similarity_score': similarity_score,
                'distance': results['distances'][0][i]
            }
            formatted_results.append(result)
        
        return formatted_results
        
    except Exception as e:
        print(f"Error in similarity search: {e}")
        return []