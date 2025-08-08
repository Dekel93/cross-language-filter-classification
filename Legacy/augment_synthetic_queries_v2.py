#!/usr/bin/env python3
"""
Smart LLM-based Synthetic Query Generator V2
Generates 2000 additional examples with improved logic and diversity
"""

import json
import random
import pandas as pd
from typing import List, Dict, Any
import time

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
    
    # Identify rare filters (used < 10 times)
    rare_filters = {}
    for category, values in filter_categories.items():
        rare_filters[category] = []
        for value in values:
            key = f"{category}:{value}"
            count = filter_counts.get(key, 0)
            if count < 10:  # Consider rare if used less than 10 times
                rare_filters[category].append(value)
    
    return rare_filters, filter_counts

def generate_logical_query_templates():
    """Generate logical query templates that make sense"""
    
    templates = [
        # Destination-focused queries
        {
            "pattern": "I want to visit {destination}",
            "filters": ["Destination"],
            "optional": ["Hotel Star", "Board Type", "Package Type"],
            "context": "travel_planning"
        },
        {
            "pattern": "Looking for hotels in {destination}",
            "filters": ["Destination"],
            "optional": ["Hotel Star", "Board Type", "Package Type", "Transfer"],
            "context": "hotel_search"
        },
        {
            "pattern": "Planning a trip to {destination}",
            "filters": ["Destination"],
            "optional": ["Hotel Star", "Board Type", "Package Type"],
            "context": "vacation_planning"
        },
        {
            "pattern": "Need accommodation in {destination}",
            "filters": ["Destination"],
            "optional": ["Hotel Star", "Board Type", "Transfer"],
            "context": "accommodation"
        },
        
        # Hotel quality focused
        {
            "pattern": "Show me {star} hotels",
            "filters": ["Hotel Star"],
            "optional": ["Destination", "Board Type", "Package Type"],
            "context": "luxury_search"
        },
        {
            "pattern": "I'm looking for {star} accommodation",
            "filters": ["Hotel Star"],
            "optional": ["Destination", "Board Type", "Transfer"],
            "context": "quality_focus"
        },
        {
            "pattern": "Best {star} options available",
            "filters": ["Hotel Star"],
            "optional": ["Destination", "Board Type"],
            "context": "best_options"
        },
        
        # Board type focused
        {
            "pattern": "I need {board} packages",
            "filters": ["Board Type"],
            "optional": ["Destination", "Hotel Star", "Package Type"],
            "context": "meal_planning"
        },
        {
            "pattern": "Looking for {board} hotels",
            "filters": ["Board Type"],
            "optional": ["Destination", "Hotel Star"],
            "context": "meal_focus"
        },
        {
            "pattern": "Hotels with {board} included",
            "filters": ["Board Type"],
            "optional": ["Destination", "Hotel Star"],
            "context": "inclusive_search"
        },
        
        # Package type focused
        {
            "pattern": "I want {package} vacation",
            "filters": ["Package Type"],
            "optional": ["Destination", "Hotel Star", "Board Type"],
            "context": "package_focus"
        },
        {
            "pattern": "Looking for {package} resorts",
            "filters": ["Package Type"],
            "optional": ["Destination", "Hotel Star", "Board Type"],
            "context": "resort_search"
        },
        
        # Transfer focused
        {
            "pattern": "Need hotels with {transfer}",
            "filters": ["Transfer"],
            "optional": ["Destination", "Hotel Star", "Board Type"],
            "context": "transfer_needed"
        },
        {
            "pattern": "Hotels that include {transfer}",
            "filters": ["Transfer"],
            "optional": ["Destination", "Hotel Star"],
            "context": "transfer_included"
        },
        
        # Luggage focused
        {
            "pattern": "Looking for hotels with {luggage}",
            "filters": ["Luggage"],
            "optional": ["Destination", "Hotel Star", "Board Type"],
            "context": "luggage_needed"
        },
        
        # Instant approval focused
        {
            "pattern": "Need {instant} options",
            "filters": ["Instant Approval"],
            "optional": ["Destination", "Hotel Star", "Board Type"],
            "context": "urgent_booking"
        },
        {
            "pattern": "Show me {instant} hotels",
            "filters": ["Instant Approval"],
            "optional": ["Destination", "Hotel Star"],
            "context": "instant_search"
        },
        
        # Multi-filter combinations
        {
            "pattern": "{star} hotels in {destination}",
            "filters": ["Destination", "Hotel Star"],
            "optional": ["Board Type", "Package Type", "Transfer"],
            "context": "quality_destination"
        },
        {
            "pattern": "{board} hotels in {destination}",
            "filters": ["Destination", "Board Type"],
            "optional": ["Hotel Star", "Package Type"],
            "context": "meal_destination"
        },
        {
            "pattern": "{package} vacation in {destination}",
            "filters": ["Destination", "Package Type"],
            "optional": ["Hotel Star", "Board Type"],
            "context": "package_destination"
        },
        {
            "pattern": "{star} {board} hotels",
            "filters": ["Hotel Star", "Board Type"],
            "optional": ["Destination", "Package Type"],
            "context": "quality_meal"
        },
        {
            "pattern": "{star} {package} resorts",
            "filters": ["Hotel Star", "Package Type"],
            "optional": ["Destination", "Board Type"],
            "context": "quality_package"
        },
        {
            "pattern": "{board} {package} packages",
            "filters": ["Board Type", "Package Type"],
            "optional": ["Destination", "Hotel Star"],
            "context": "meal_package"
        },
        
        # Complex combinations
        {
            "pattern": "{star} {board} hotels in {destination}",
            "filters": ["Destination", "Hotel Star", "Board Type"],
            "optional": ["Package Type", "Transfer"],
            "context": "complex_quality"
        },
        {
            "pattern": "{package} {board} vacation in {destination}",
            "filters": ["Destination", "Board Type", "Package Type"],
            "optional": ["Hotel Star", "Transfer"],
            "context": "complex_package"
        },
        {
            "pattern": "{star} {package} resorts with {transfer}",
            "filters": ["Hotel Star", "Package Type", "Transfer"],
            "optional": ["Destination", "Board Type"],
            "context": "complex_transfer"
        }
    ]
    
    return templates

def get_natural_variations(template_pattern: str, context: str) -> List[str]:
    """Get natural language variations for a template"""
    
    base_variations = [
        template_pattern,
        f"I'm {template_pattern}",
        f"I need {template_pattern}",
        f"Can you show me {template_pattern}",
        f"Looking for {template_pattern}",
        f"Search for {template_pattern}",
        f"Find {template_pattern}",
        f"Book {template_pattern}",
        f"Reserve {template_pattern}",
        f"Get {template_pattern}",
        f"Help me find {template_pattern}",
        f"I'd like {template_pattern}",
        f"Interested in {template_pattern}",
        f"Want to book {template_pattern}",
        f"Planning to stay at {template_pattern}"
    ]
    
    # Context-specific variations
    if context == "travel_planning":
        base_variations.extend([
            f"Planning a trip to {template_pattern}",
            f"Going to {template_pattern}",
            f"Traveling to {template_pattern}",
            f"Visiting {template_pattern}"
        ])
    elif context == "hotel_search":
        base_variations.extend([
            f"Hotel options in {template_pattern}",
            f"Accommodation in {template_pattern}",
            f"Places to stay in {template_pattern}",
            f"Lodging in {template_pattern}"
        ])
    elif context == "luxury_search":
        base_variations.extend([
            f"Premium {template_pattern}",
            f"Luxury {template_pattern}",
            f"High-end {template_pattern}",
            f"Upscale {template_pattern}"
        ])
    elif context == "urgent_booking":
        base_variations.extend([
            f"Urgent need for {template_pattern}",
            f"Last minute {template_pattern}",
            f"Quick booking for {template_pattern}",
            f"Immediate {template_pattern}"
        ])
    
    return base_variations

def format_filter_for_query(filter_type: str, value: str) -> str:
    """Format filter value appropriately for natural language"""
    
    if filter_type == "Destination":
        return value
    
    elif filter_type == "Hotel Star":
        if value == "5 Stars":
            return "5-star" if random.random() < 0.5 else "five-star"
        elif value == "4 Stars":
            return "4-star" if random.random() < 0.5 else "four-star"
        elif value == "3 Stars":
            return "3-star" if random.random() < 0.5 else "three-star"
        elif value == "2 Stars":
            return "2-star" if random.random() < 0.5 else "two-star"
        elif value == "No Stars":
            return "budget" if random.random() < 0.7 else "no-star"
        else:
            return value.lower()
    
    elif filter_type == "Board Type":
        if value == "All Inclusive":
            return "all-inclusive" if random.random() < 0.6 else "all inclusive"
        elif value == "Half Board":
            return "half-board" if random.random() < 0.6 else "half board"
        elif value == "Full Board":
            return "full-board" if random.random() < 0.6 else "full board"
        elif value == "Room Only":
            return "room-only" if random.random() < 0.6 else "room only"
        elif value == "Bed and Breakfast":
            return "bed and breakfast" if random.random() < 0.7 else "B&B"
        elif value == "Ultra All Inclusive":
            return "ultra all-inclusive" if random.random() < 0.6 else "premium all-inclusive"
        elif value == "Kosher Half Board":
            return "kosher half-board" if random.random() < 0.6 else "kosher half board"
        elif value == "Premium All Inclusive":
            return "premium all-inclusive" if random.random() < 0.6 else "luxury all-inclusive"
        else:
            return value.lower()
    
    elif filter_type == "Package Type":
        if value == "Adults Only":
            return "adults-only" if random.random() < 0.6 else "adults only"
        elif value == "Water Park":
            return "water park" if random.random() < 0.7 else "aquapark"
        elif value == "Youth Package":
            return "youth package" if random.random() < 0.7 else "young travelers"
        elif value == "Kosher Package":
            return "kosher package" if random.random() < 0.7 else "kosher-friendly"
        elif value == "General Audience":
            return "family-friendly" if random.random() < 0.6 else "general audience"
        else:
            return value.lower()
    
    elif filter_type == "Transfer":
        if value == "Transfer Included":
            return "transfer included" if random.random() < 0.6 else "airport transfer"
        else:
            return value.lower()
    
    elif filter_type == "Luggage":
        if value == "Luggage Included":
            return "luggage included" if random.random() < 0.6 else "baggage included"
        elif value == "No Luggage":
            return "no luggage" if random.random() < 0.6 else "without luggage"
        else:
            return value.lower()
    
    elif filter_type == "Instant Approval":
        if value == "Instant Approval Hotels":
            return "instant approval" if random.random() < 0.6 else "immediate booking"
        else:
            return value.lower()
    
    else:
        return value.lower()

def generate_single_query_v2(filter_categories: Dict, rare_filters: Dict, 
                            filter_counts: Dict, existing_queries: List[Dict]) -> Dict:
    """Generate a single synthetic query with improved logic"""
    
    # Get templates
    templates = generate_logical_query_templates()
    template = random.choice(templates)
    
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
    
    # Extract filter lists
    destinations = filter_categories.get('Destination', [])
    hotel_stars = filter_categories.get('Hotel Star', [])
    board_types = filter_categories.get('Board Type', [])
    package_types = filter_categories.get('Package Type', [])
    transfers = filter_categories.get('Transfer', [])
    luggage = filter_categories.get('Luggage', [])
    instant_approvals = filter_categories.get('Instant Approval', [])
    
    # Build query parts
    query_parts = {}
    
    # Add required filters from template
    for filter_type in template["filters"]:
        if filter_type == "Destination":
            # Prioritize rare destinations
            rare_dests = rare_filters.get('Destination', [])
            if rare_dests and random.random() < 0.5:  # 50% chance to use rare destination
                dest = random.choice(rare_dests)
            else:
                dest = random.choice(destinations)
            labels["Destination"].append(dest)
            query_parts["destination"] = dest
            
        elif filter_type == "Hotel Star":
            star = random.choice(hotel_stars)
            labels["Hotel Star"].append(star)
            query_parts["star"] = format_filter_for_query("Hotel Star", star)
            
        elif filter_type == "Board Type":
            # Prioritize rare board types
            rare_boards = rare_filters.get('Board Type', [])
            if rare_boards and random.random() < 0.6:
                board = random.choice(rare_boards)
            else:
                board = random.choice(board_types)
            labels["Board Type"].append(board)
            query_parts["board"] = format_filter_for_query("Board Type", board)
            
        elif filter_type == "Package Type":
            # Prioritize rare package types
            rare_packages = rare_filters.get('Package Type', [])
            if rare_packages and random.random() < 0.7:
                package = random.choice(rare_packages)
            else:
                package = random.choice(package_types)
            labels["Package Type"].append(package)
            query_parts["package"] = format_filter_for_query("Package Type", package)
            
        elif filter_type == "Transfer":
            transfer = random.choice(transfers)
            labels["Transfer"].append(transfer)
            query_parts["transfer"] = format_filter_for_query("Transfer", transfer)
            
        elif filter_type == "Luggage":
            luggage_item = random.choice(luggage)
            labels["Luggage"].append(luggage_item)
            query_parts["luggage"] = format_filter_for_query("Luggage", luggage_item)
            
        elif filter_type == "Instant Approval":
            instant = random.choice(instant_approvals)
            labels["Instant Approval"].append(instant)
            query_parts["instant"] = format_filter_for_query("Instant Approval", instant)
    
    # Add optional filters (30-50% chance each)
    if random.random() < 0.4 and not labels["Hotel Star"]:
        star = random.choice(hotel_stars)
        labels["Hotel Star"].append(star)
        query_parts["star"] = format_filter_for_query("Hotel Star", star)
    
    if random.random() < 0.3 and not labels["Board Type"]:
        rare_boards = rare_filters.get('Board Type', [])
        if rare_boards and random.random() < 0.5:
            board = random.choice(rare_boards)
        else:
            board = random.choice(board_types)
        labels["Board Type"].append(board)
        query_parts["board"] = format_filter_for_query("Board Type", board)
    
    if random.random() < 0.3 and not labels["Package Type"]:
        rare_packages = rare_filters.get('Package Type', [])
        if rare_packages and random.random() < 0.6:
            package = random.choice(rare_packages)
        else:
            package = random.choice(package_types)
        labels["Package Type"].append(package)
        query_parts["package"] = format_filter_for_query("Package Type", package)
    
    if random.random() < 0.25 and not labels["Transfer"]:
        transfer = random.choice(transfers)
        labels["Transfer"].append(transfer)
        query_parts["transfer"] = format_filter_for_query("Transfer", transfer)
    
    # Build the query using the template pattern
    try:
        query = template["pattern"].format(**query_parts)
    except KeyError:
        # Fallback if template formatting fails
        query_parts_list = []
        for key, value in query_parts.items():
            if key == "destination":
                query_parts_list.append(f"in {value}")
            elif key == "star":
                query_parts_list.append(f"{value} hotels")
            elif key == "board":
                query_parts_list.append(f"with {value}")
            elif key == "package":
                query_parts_list.append(f"{value} options")
            elif key == "transfer":
                query_parts_list.append(f"including {value}")
            elif key == "luggage":
                query_parts_list.append(f"with {value}")
            elif key == "instant":
                query_parts_list.append(f"{value} hotels")
        
        query = "Looking for " + " ".join(query_parts_list)
    
    # Get natural variations
    variations = get_natural_variations(query, template["context"])
    query = random.choice(variations)
    
    # Add some contextual phrases
    contextual_phrases = [
        "for next month",
        "for summer vacation",
        "for our honeymoon",
        "for a business trip",
        "for a family vacation",
        "for a romantic getaway",
        "for a weekend trip",
        "for the holidays",
        "for spring break",
        "for a winter vacation"
    ]
    
    if random.random() < 0.3:  # 30% chance to add context
        query += f" {random.choice(contextual_phrases)}"
    
    return {
        "query": query,
        "labels": labels
    }

def generate_batch_v2(batch_size: int = 10) -> List[Dict]:
    """Generate a batch of synthetic queries with improved logic"""
    existing_queries, filter_categories = load_data()
    rare_filters, filter_counts = analyze_rare_filters(existing_queries, filter_categories)
    
    batch = []
    for _ in range(batch_size):
        query = generate_single_query_v2(filter_categories, rare_filters, filter_counts, existing_queries)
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
    """Main function to generate 2000 new examples"""
    print("🚀 Starting V2 smart synthetic query generation...")
    print("📊 Target: 2000 new examples with improved logic and diversity")
    
    total_generated = 0
    batch_size = 10
    
    while total_generated < 2000:
        # Generate batch
        batch = generate_batch_v2(batch_size)
        
        # Append to file
        append_to_file(batch)
        
        total_generated += batch_size
        print(f"📈 Progress: {total_generated}/2000 ({total_generated/20:.1f}%)")
        
        # Small delay to avoid overwhelming the system
        time.sleep(0.1)
    
    print("🎉 V2 Generation complete!")
    print(f"✅ Generated {total_generated} new synthetic queries")
    print("📁 Updated: synthetic_queries.json")

if __name__ == "__main__":
    main() 