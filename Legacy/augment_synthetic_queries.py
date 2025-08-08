#!/usr/bin/env python3
"""
Smart LLM-based Synthetic Query Generator
Generates 1000 additional examples with rare filters included
"""

import json
import random
import pandas as pd
from typing import List, Dict, Any
import time

# Load existing data and filters
def load_data():
    """Load existing synthetic queries and filter inventory"""
    with open('synthetic_queries.json', 'r', encoding='utf-8') as f:
        existing_queries = json.load(f)
    
    filters_df = pd.read_csv('filter_inventory.csv')
    
    # Group filters by category
    filter_categories = {}
    for _, row in filters_df.iterrows():
        category = row['category']
        value = row['value_en']
        if category not in filter_categories:
            filter_categories[category] = []
        filter_categories[category].append(value)
    
    return existing_queries, filter_categories

def analyze_rare_filters(existing_queries: List[Dict], filter_categories: Dict) -> Dict:
    """Analyze which filters are rare in existing data"""
    filter_counts = {}
    
    # Count occurrences of each filter
    for query in existing_queries:
        for category, values in query['labels'].items():
            for value in values:
                key = f"{category}:{value}"
                filter_counts[key] = filter_counts.get(key, 0) + 1
    
    # Identify rare filters (used < 5 times)
    rare_filters = {}
    for category, values in filter_categories.items():
        rare_filters[category] = []
        for value in values:
            key = f"{category}:{value}"
            count = filter_counts.get(key, 0)
            if count < 5:  # Consider rare if used less than 5 times
                rare_filters[category].append(value)
    
    return rare_filters, filter_counts

def generate_query_template(destinations: List[str], hotel_stars: List[str], 
                          board_types: List[str], package_types: List[str],
                          transfers: List[str], luggage: List[str], 
                          instant_approvals: List[str]) -> Dict:
    """Generate a query template with smart combinations"""
    
    # Smart combinations that make sense
    templates = [
        # Luxury combinations
        {
            "pattern": "luxury {star} hotel in {destination}",
            "filters": ["Destination", "Hotel Star"],
            "board_boost": 0.7,  # 70% chance to add board type
            "transfer_boost": 0.6  # 60% chance to add transfer
        },
        {
            "pattern": "{destination} {star} resort with {board}",
            "filters": ["Destination", "Hotel Star", "Board Type"],
            "package_boost": 0.5,
            "transfer_boost": 0.4
        },
        {
            "pattern": "{board} package in {destination}",
            "filters": ["Destination", "Board Type"],
            "star_boost": 0.6,
            "package_boost": 0.3
        },
        {
            "pattern": "{destination} {package} vacation",
            "filters": ["Destination", "Package Type"],
            "star_boost": 0.5,
            "board_boost": 0.4
        },
        {
            "pattern": "{star} hotel {destination} {transfer}",
            "filters": ["Destination", "Hotel Star", "Transfer"],
            "board_boost": 0.3,
            "luggage_boost": 0.4
        },
        {
            "pattern": "{destination} {package} with {luggage}",
            "filters": ["Destination", "Package Type", "Luggage"],
            "star_boost": 0.4,
            "board_boost": 0.3
        },
        {
            "pattern": "{instant} {star} in {destination}",
            "filters": ["Destination", "Hotel Star", "Instant Approval"],
            "board_boost": 0.3,
            "transfer_boost": 0.3
        },
        {
            "pattern": "{board} {package} {destination}",
            "filters": ["Destination", "Board Type", "Package Type"],
            "star_boost": 0.4,
            "transfer_boost": 0.2
        }
    ]
    
    return random.choice(templates)

def generate_single_query(filter_categories: Dict, rare_filters: Dict, 
                         filter_counts: Dict, existing_queries: List[Dict]) -> Dict:
    """Generate a single synthetic query with smart filter selection"""
    
    # Extract filter lists
    destinations = filter_categories.get('Destination', [])
    hotel_stars = filter_categories.get('Hotel Star', [])
    board_types = filter_categories.get('Board Type', [])
    package_types = filter_categories.get('Package Type', [])
    transfers = filter_categories.get('Transfer', [])
    luggage = filter_categories.get('Luggage', [])
    instant_approvals = filter_categories.get('Instant Approval', [])
    
    # Get template
    template = generate_query_template(destinations, hotel_stars, board_types, 
                                     package_types, transfers, luggage, instant_approvals)
    
    # Initialize labels
    labels = {
        "Destination": [],
        "Hotel Star": [],
        "Board Type": [],
        "Package Type": [],
        "Transfer": [],
        "Luggage": [],
        "Instant Approval": [],
        "Hotel Name": []
    }
    
    # Build query text
    query_parts = []
    
    # Add required filters from template
    for filter_type in template["filters"]:
        if filter_type == "Destination":
            # Prioritize rare destinations
            rare_dests = rare_filters.get('Destination', [])
            if rare_dests and random.random() < 0.4:  # 40% chance to use rare destination
                dest = random.choice(rare_dests)
            else:
                dest = random.choice(destinations)
            labels["Destination"].append(dest)
            query_parts.append(dest)
            
        elif filter_type == "Hotel Star":
            star = random.choice(hotel_stars)
            labels["Hotel Star"].append(star)
            query_parts.append(star.lower().replace(" stars", "*").replace(" star", "*"))
            
        elif filter_type == "Board Type":
            # Prioritize rare board types
            rare_boards = rare_filters.get('Board Type', [])
            if rare_boards and random.random() < 0.5:
                board = random.choice(rare_boards)
            else:
                board = random.choice(board_types)
            labels["Board Type"].append(board)
            query_parts.append(board.lower())
            
        elif filter_type == "Package Type":
            # Prioritize rare package types
            rare_packages = rare_filters.get('Package Type', [])
            if rare_packages and random.random() < 0.6:
                package = random.choice(rare_packages)
            else:
                package = random.choice(package_types)
            labels["Package Type"].append(package)
            query_parts.append(package.lower())
            
        elif filter_type == "Transfer":
            transfer = random.choice(transfers)
            labels["Transfer"].append(transfer)
            query_parts.append("with transfer" if "included" in transfer.lower() else "transfer")
            
        elif filter_type == "Luggage":
            luggage_item = random.choice(luggage)
            labels["Luggage"].append(luggage_item)
            query_parts.append("luggage included" if "included" in luggage_item.lower() else "no luggage")
            
        elif filter_type == "Instant Approval":
            instant = random.choice(instant_approvals)
            labels["Instant Approval"].append(instant)
            query_parts.append("instant approval")
    
    # Add optional filters based on template boosts
    if random.random() < template.get("board_boost", 0):
        if not labels["Board Type"]:  # Only add if not already present
            rare_boards = rare_filters.get('Board Type', [])
            if rare_boards and random.random() < 0.4:
                board = random.choice(rare_boards)
            else:
                board = random.choice(board_types)
            labels["Board Type"].append(board)
            query_parts.append(f"with {board.lower()}")
    
    if random.random() < template.get("star_boost", 0):
        if not labels["Hotel Star"]:  # Only add if not already present
            star = random.choice(hotel_stars)
            labels["Hotel Star"].append(star)
            query_parts.append(star.lower().replace(" stars", "*").replace(" star", "*"))
    
    if random.random() < template.get("package_boost", 0):
        if not labels["Package Type"]:  # Only add if not already present
            rare_packages = rare_filters.get('Package Type', [])
            if rare_packages and random.random() < 0.5:
                package = random.choice(rare_packages)
            else:
                package = random.choice(package_types)
            labels["Package Type"].append(package)
            query_parts.append(package.lower())
    
    if random.random() < template.get("transfer_boost", 0):
        if not labels["Transfer"]:  # Only add if not already present
            transfer = random.choice(transfers)
            labels["Transfer"].append(transfer)
            query_parts.append("with transfer" if "included" in transfer.lower() else "transfer")
    
    if random.random() < template.get("luggage_boost", 0):
        if not labels["Luggage"]:  # Only add if not already present
            luggage_item = random.choice(luggage)
            labels["Luggage"].append(luggage_item)
            query_parts.append("luggage included" if "included" in luggage_item.lower() else "no luggage")
    
    # Build final query
    query = " ".join(query_parts)
    
    # Add some natural language variations
    variations = [
        f"Looking for {query}",
        f"I need {query}",
        f"Show me {query}",
        f"Find {query}",
        f"Search for {query}",
        f"Best {query}",
        f"Top {query}",
        f"Cheap {query}",
        f"Luxury {query}",
        f"Family {query}",
        f"Romantic {query}",
        f"Budget {query}",
        f"Premium {query}",
        f"Affordable {query}",
        f"Exclusive {query}"
    ]
    
    query = random.choice(variations)
    
    return {
        "query": query,
        "labels": labels
    }

def generate_batch(batch_size: int = 10) -> List[Dict]:
    """Generate a batch of synthetic queries"""
    existing_queries, filter_categories = load_data()
    rare_filters, filter_counts = analyze_rare_filters(existing_queries, filter_categories)
    
    batch = []
    for _ in range(batch_size):
        query = generate_single_query(filter_categories, rare_filters, filter_counts, existing_queries)
        batch.append(query)
    
    return batch

def append_to_file(new_queries: List[Dict], filename: str = 'synthetic_queries.json'):
    """Append new queries to existing file"""
    # Read existing data
    with open(filename, 'r', encoding='utf-8') as f:
        existing_data = json.load(f)
    
    # Append new queries
    existing_data.extend(new_queries)
    
    # Write back to file
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(existing_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ Added {len(new_queries)} new queries. Total: {len(existing_data)}")

def main():
    """Main function to generate 1000 new examples"""
    print("🚀 Starting smart synthetic query generation...")
    print("📊 Target: 1000 new examples with rare filters included")
    
    total_generated = 0
    batch_size = 10
    
    while total_generated < 1000:
        # Generate batch
        batch = generate_batch(batch_size)
        
        # Append to file
        append_to_file(batch)
        
        total_generated += batch_size
        print(f"📈 Progress: {total_generated}/1000 ({total_generated/10:.1f}%)")
        
        # Small delay to avoid overwhelming the system
        time.sleep(0.1)
    
    print("🎉 Generation complete!")
    print(f"✅ Generated {total_generated} new synthetic queries")
    print("📁 Updated: synthetic_queries.json")

if __name__ == "__main__":
    main()