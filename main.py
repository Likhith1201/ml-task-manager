import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import random
import os

# Initialize or load tasks from a CSV file
def load_tasks():
    if os.path.exists('tasks.csv'):
        return pd.read_csv('tasks.csv')
    else:
        return pd.DataFrame(columns=['description', 'priority'])

tasks = load_tasks()

# Function to save tasks to a CSV file
def save_tasks():
    tasks.to_csv('tasks.csv', index=False)

# Train the task priority classifier model dynamically
def train_model():
    global tasks
    # The model needs at least 2 unique classes to train (e.g., High and Low)
    if len(tasks) >= 2 and tasks['priority'].nunique() > 1:
        try:
            vectorizer = CountVectorizer()
            clf = MultinomialNB()
            model = make_pipeline(vectorizer, clf)
            model.fit(tasks['description'], tasks['priority'])
            return model
        except Exception:
            return None
    return None

# Function to add a task to the list
def add_task(description, priority):
    global tasks
    new_task = pd.DataFrame({'description': [description], 'priority': [priority]})
    tasks = pd.concat([tasks, new_task], ignore_index=True)
    save_tasks()

# Function to remove a task by description
def remove_task(description):
    global tasks
    if description in tasks['description'].values:
        tasks = tasks[tasks['description'] != description]
        save_tasks()
        print("Task removed successfully.")
    else:
        print("Task not found.")

# Function to list all tasks
def list_tasks():
    if tasks.empty:
        print("\nNo tasks available.")
    else:
        print("\n--- Current Tasks ---")
        print(tasks.to_string(index=False))

# Function to recommend a task based on machine learning heuristics
def recommend_task():
    global tasks
    model = train_model()
    
    if tasks.empty:
        print("No tasks available for recommendations.")
        return

    # If the ML model is successfully trained, let's predict/recommend
    if model is not None:
        # Predict priorities for all tasks to find the best match
        predictions = model.predict(tasks['description'])
        high_indices = [i for i, pred in enumerate(predictions) if pred == 'High']
        
        if high_indices:
            random_idx = random.choice(high_indices)
            rec_task = tasks.iloc[random_idx]
            print(f"\n[ML Recommendation] Recommended task: {rec_task['description']} - Predicted Priority: High")
            return

    # Fallback heuristic: If ML isn't trained yet or no predicted high priority, pull actual High priority tasks
    high_priority_tasks = tasks[tasks['priority'] == 'High']
    if not high_priority_tasks.empty:
        random_task = random.choice(high_priority_tasks['description'].tolist())
        print(f"\n[Heuristic Recommendation] Recommended task: {random_task} - Priority: High")
    else:
        # Ultimate fallback: Pick any random task
        random_task = random.choice(tasks['description'].tolist())
        random_priority = tasks[tasks['description'] == random_task]['priority'].values[0]
        print(f"\n[Fallback Recommendation] Recommended task: {random_task} - Priority: {random_priority}")

# Main menu loop
while True:
    print("\n====================")
    print("Task Management App")
    print("====================")
    print("1. Add Task")
    print("2. Remove Task")
    print("3. List Tasks")
    print("4. Recommend Task")
    print("5. Exit")

    choice = input("Select an option: ")

    if choice == "1":
        description = input("Enter task description: ")
        priority = input("Enter task priority (Low/Medium/High): ").capitalize()
        if priority in ["Low", "Medium", "High"]:
            add_task(description, priority)
            print("Task added successfully.")
        else:
            print("Invalid priority! Please enter Low, Medium, or High.")

    elif choice == "2":
        description = input("Enter task description to remove: ")
        remove_task(description)

    elif choice == "3":
        list_tasks()

    elif choice == "4":
        recommend_task()

    elif choice == "5":
        print("Goodbye!")
        break

    else:
        print("Invalid option. Please select a valid option.")