#!/usr/bin/env python3
"""
LLM-based Query Augmentation Script
Takes existing examples and creates variations with same filters but different query text
"""

import json
import random
import pandas as pd
from typing import List, Dict, Any
import time
import re

def load_data():
    """Load existing synthetic queries"""
    with open('synthetic_queries.json', 'r', encoding='utf-8') as f:
        existing_queries = json.load(f)
    return existing_queries

def extract_filters_from_labels(labels: Dict) -> str:
    """Extract filter information as text for LLM context"""
    filter_texts = []
    
    for category, values in labels.items():
        if values:  # Only include non-empty categories
            if category == "Destination":
                filter_texts.append(f"destinations: {', '.join(values)}")
            elif category == "Hotel Star":
                filter_texts.append(f"hotel rating: {', '.join(values)}")
            elif category == "Board Type":
                filter_texts.append(f"meal plan: {', '.join(values)}")
            elif category == "Package Type":
                filter_texts.append(f"package type: {', '.join(values)}")
            elif category == "Transfer":
                filter_texts.append(f"transfer: {', '.join(values)}")
            elif category == "Luggage":
                filter_texts.append(f"luggage: {', '.join(values)}")
            elif category == "Instant Approval":
                filter_texts.append(f"booking type: {', '.join(values)}")
            elif category == "Hotel Name":
                filter_texts.append(f"specific hotel: {', '.join(values)}")
    
    return "; ".join(filter_texts)

def generate_query_variations_with_llm_logic(original_query: str, filters_text: str) -> List[str]:
    """
    Generate query variations using LLM-like logic without actual API calls
    This simulates how an LLM would paraphrase the query while keeping the same meaning
    """
    
    # Extract key information from the original query
    query_lower = original_query.lower()
    
    # Define variation patterns based on query type
    variations = []
    
    # Pattern 1: Different action verbs
    action_variations = [
        "I want to",
        "I need to",
        "I'm looking for",
        "I'd like to",
        "Can you help me find",
        "Show me",
        "Find me",
        "Book me",
        "Reserve",
        "Get me",
        "I'm searching for",
        "I'm planning",
        "I'm interested in",
        "I want",
        "I need"
    ]
    
    # Pattern 2: Different sentence structures
    structure_variations = [
        "{}",
        "{} please",
        "{} for my trip",
        "{} for vacation",
        "{} for travel",
        "{} options",
        "{} available",
        "{} that match my criteria",
        "{} that fit my requirements"
    ]
    
    # Pattern 3: Add context phrases
    context_phrases = [
        "",
        " for next month",
        " for summer",
        " for winter",
        " for the holidays",
        " for a weekend trip",
        " for a business trip",
        " for a family vacation",
        " for a romantic getaway",
        " for a honeymoon",
        " for spring break"
    ]
    
    # Pattern 4: Different emphasis
    emphasis_variations = [
        "{}",
        "preferably {}",
        "ideally {}",
        "specifically {}",
        "exactly {}",
        "precisely {}"
    ]
    
    # Pattern 5: Question format variations
    question_variations = [
        "{}?",
        "Do you have {}?",
        "Are there any {}?",
        "Can you find {}?",
        "Is it possible to get {}?",
        "What {} options are available?",
        "Which {} would you recommend?"
    ]
    
    # Generate variations based on the original query structure
    base_query = original_query
    
    # Remove common prefixes to get the core query
    prefixes_to_remove = [
        "looking for ", "i want ", "i need ", "show me ", "find ", 
        "search for ", "book ", "reserve ", "get ", "i'm looking for ",
        "i'd like ", "can you show me ", "help me find "
    ]
    
    core_query = base_query.lower()
    for prefix in prefixes_to_remove:
        if core_query.startswith(prefix):
            core_query = core_query[len(prefix):]
            break
    
    # Capitalize first letter
    core_query = core_query.capitalize()
    
    # Generate variations
    for action in random.sample(action_variations, 3):  # Use 3 random action verbs
        for structure in random.sample(structure_variations, 2):  # Use 2 random structures
            for emphasis in random.sample(emphasis_variations, 2):  # Use 2 random emphasis
                for context in random.sample(context_phrases, 2):  # Use 2 random contexts
                    for question in random.sample(question_variations, 2):  # Use 2 random question formats
                        
                        # Create variation
                        variation = f"{action} {core_query}"
                        variation = structure.format(variation)
                        variation = emphasis.format(variation)
                        variation = question.format(variation)
                        variation += context
                        
                        # Clean up the variation
                        variation = re.sub(r'\s+', ' ', variation)  # Remove extra spaces
                        variation = variation.strip()
                        
                        # Ensure it's different from original
                        if variation.lower() != original_query.lower():
                            variations.append(variation)
    
    # Add some specific paraphrasing based on query content
    if "hotel" in query_lower:
        hotel_variations = [
            f"Accommodation options for {core_query}",
            f"Places to stay for {core_query}",
            f"Lodging choices for {core_query}",
            f"Hotel bookings for {core_query}",
            f"Resort options for {core_query}"
        ]
        variations.extend(hotel_variations)
    
    if "vacation" in query_lower or "trip" in query_lower:
        vacation_variations = [
            f"Travel arrangements for {core_query}",
            f"Holiday packages for {core_query}",
            f"Vacation deals for {core_query}",
            f"Travel options for {core_query}",
            f"Getaway packages for {core_query}"
        ]
        variations.extend(vacation_variations)
    
    if "star" in query_lower or "stars" in query_lower:
        star_variations = [
            f"High-quality options for {core_query}",
            f"Premium accommodation for {core_query}",
            f"Luxury options for {core_query}",
            f"Upscale hotels for {core_query}",
            f"Top-rated accommodation for {core_query}"
        ]
        variations.extend(star_variations)
    
    # Add some natural language variations
    natural_variations = [
        f"Hey, I'm interested in {core_query}",
        f"Hi, can you help with {core_query}?",
        f"Hello, I'm planning {core_query}",
        f"Good morning, I need {core_query}",
        f"Hi there, looking for {core_query}",
        f"Hello, I want to book {core_query}",
        f"Hi, I'm searching for {core_query}",
        f"Good day, I need help with {core_query}"
    ]
    variations.extend(natural_variations)
    
    # Add some urgency variations
    urgency_variations = [
        f"Urgent: need {core_query}",
        f"Last minute: looking for {core_query}",
        f"Quick booking for {core_query}",
        f"ASAP: need {core_query}",
        f"Immediate requirement: {core_query}",
        f"Rush booking for {core_query}"
    ]
    variations.extend(urgency_variations)
    
    # Add some budget-conscious variations
    budget_variations = [
        f"Affordable options for {core_query}",
        f"Budget-friendly {core_query}",
        f"Cheap {core_query}",
        f"Economical {core_query}",
        f"Best value for {core_query}",
        f"Cost-effective {core_query}"
    ]
    variations.extend(budget_variations)
    
    # Add some luxury variations
    luxury_variations = [
        f"Premium {core_query}",
        f"Luxury {core_query}",
        f"High-end {core_query}",
        f"Exclusive {core_query}",
        f"Upscale {core_query}",
        f"Deluxe {core_query}"
    ]
    variations.extend(luxury_variations)
    
    # Remove duplicates and limit to reasonable number
    unique_variations = list(set(variations))
    return unique_variations[:15]  # Return up to 15 unique variations

def augment_batch_with_variations(batch: List[Dict]) -> List[Dict]:
    """Augment a batch of examples with query variations"""
    augmented_batch = []
    
    for example in batch:
        original_query = example['query']
        labels = example['labels']
        
        # Extract filters as text
        filters_text = extract_filters_from_labels(labels)
        
        # Generate variations
        variations = generate_query_variations_with_llm_logic(original_query, filters_text)
        
        # Create new examples with variations
        for variation in variations:
            new_example = {
                'query': variation,
                'labels': labels.copy()  # Same labels, different query
            }
            augmented_batch.append(new_example)
    
    return augmented_batch

def process_all_examples_in_batches():
    """Process all examples in batches of 10, creating variations"""
    
    print("🚀 Starting LLM-based query augmentation...")
    print("📊 Target: Double the dataset size with query variations")
    
    # Load existing data
    existing_queries = load_data()
    total_original = len(existing_queries)
    
    print(f"📈 Original dataset size: {total_original} examples")
    
    # Process in batches of 10
    batch_size = 10
    total_processed = 0
    total_augmented = 0
    
    # Create new file for augmented data
    augmented_queries = []
    
    for i in range(0, total_original, batch_size):
        # Get current batch
        batch = existing_queries[i:i + batch_size]
        
        # Augment the batch
        augmented_batch = augment_batch_with_variations(batch)
        
        # Add original examples and augmented examples
        augmented_queries.extend(batch)  # Keep originals
        augmented_queries.extend(augmented_batch)  # Add variations
        
        total_processed += len(batch)
        total_augmented += len(augmented_batch)
        
        # Progress update
        progress = (total_processed / total_original) * 100
        print(f"📈 Progress: {total_processed}/{total_original} ({progress:.1f}%) - Added {len(augmented_batch)} variations")
        
        # Small delay to avoid overwhelming
        time.sleep(0.1)
    
    # Save the augmented dataset
    with open('synthetic_queries.json', 'w', encoding='utf-8') as f:
        json.dump(augmented_queries, f, indent=2, ensure_ascii=False)
    
    print("🎉 Augmentation complete!")
    print(f"✅ Original examples: {total_original}")
    print(f"✅ New variations: {total_augmented}")
    print(f"✅ Total dataset: {len(augmented_queries)}")
    print(f"📈 Dataset size increase: {((len(augmented_queries) / total_original) - 1) * 100:.1f}%")
    print("📁 Updated: synthetic_queries.json")

def show_example_variations():
    """Show some example variations for demonstration"""
    print("\n🔍 Example Variations Generated:")
    
    # Load a few examples
    existing_queries = load_data()
    sample_examples = existing_queries[:3]
    
    for i, example in enumerate(sample_examples, 1):
        print(f"\n📝 Original Example {i}:")
        print(f"   Query: {example['query']}")
        
        # Extract filters
        filters_text = extract_filters_from_labels(example['labels'])
        print(f"   Filters: {filters_text}")
        
        # Generate variations
        variations = generate_query_variations_with_llm_logic(example['query'], filters_text)
        
        print(f"   Variations:")
        for j, variation in enumerate(variations[:5], 1):  # Show first 5 variations
            print(f"     {j}. {variation}")
        
        if len(variations) > 5:
            print(f"     ... and {len(variations) - 5} more variations")

def main():
    """Main function"""
    print("🎯 LLM-based Query Augmentation Script")
    print("=" * 50)
    
    # Show example variations first
    show_example_variations()
    
    # Ask for confirmation
    print("\n" + "=" * 50)
    response = input("Do you want to proceed with augmenting the entire dataset? (y/n): ")
    
    if response.lower() in ['y', 'yes']:
        process_all_examples_in_batches()
    else:
        print("❌ Augmentation cancelled.")

if __name__ == "__main__":
    main() 