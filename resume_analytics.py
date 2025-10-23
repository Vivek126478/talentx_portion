import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import requests

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = "llama-3.1-8b-instant"

def initialize_llm():
    """
    Checks for API key and initializes the ChatGroq LLM.
    """
    if not GROQ_API_KEY:
        print("Error: GROQ_API_KEY not found.")
        print("Please create a .env file and add your Groq API key.")
        return None
        
    try:
        llm = ChatGroq(
            model=GROQ_MODEL,
            groq_api_key=GROQ_API_KEY
        )
        return llm
    except Exception as e:
        print(f"Error initializing Groq LLM: {e}")
        return None

def get_structured_json_output(llm, system_message, human_prompt):
    """
    A generic function to call the LLM and get a structured JSON output.
    """
    messages = [
        SystemMessage(content=system_message),
        HumanMessage(content=human_prompt)
    ]
    
    try:
        json_llm = llm.bind(response_format={"type": "json_object"})
        response = json_llm.invoke(messages)
        return json.loads(response.content)
    except json.JSONDecodeError as e:
        print(f"Error: Failed to decode JSON from LLM response.")
        print(f"Raw response: {response.content}")
        return None
    except Exception as e:
        print(f"Error calling Groq or parsing JSON: {e}")
        return None

def generate_skills_heatmap(resume_data, job_market_data, llm):
    """
    Generate skills heatmap visualization and analysis
    """
    print("--- Generating Skills Heatmap Analysis ---")
    
    system_message = """
    You are a career analytics expert. Analyze the resume skills against 
    current job market trends and provide insights about which skills are 
    most in demand.
    """
    
    human_prompt = f"""
    Resume Skills Data:
    {json.dumps(resume_data, indent=2)}
    
    Job Market Trends (sample):
    {json.dumps(job_market_data, indent=2)}
    
    Provide a JSON analysis with:
    1. skills_frequency: frequency of each skill in job market
    2. high_demand_skills: skills with highest demand
    3. missing_high_demand_skills: high-demand skills missing from resume
    4. skill_gap_analysis: detailed gap analysis
    
    Return as JSON object.
    """
    
    analysis = get_structured_json_output(llm, system_message, human_prompt)
    
    # Generate visualization
    if analysis and 'skills_frequency' in analysis:
        skills = list(analysis['skills_frequency'].keys())[:10]
        frequencies = list(analysis['skills_frequency'].values())[:10]
        
        plt.figure(figsize=(12, 8))
        sns.barplot(x=frequencies, y=skills, palette="viridis")
        plt.title('Top 10 Skills in Current Job Market')
        plt.xlabel('Frequency in Job Postings')
        plt.tight_layout()
        plt.savefig('skills_heatmap.png', dpi=300, bbox_inches='tight')
        print("Skills heatmap saved as 'skills_heatmap.png'")
    
    return analysis

def career_trajectory_analysis(resume_data, llm):
    """
    Analyze career trajectory and suggest next logical roles
    """
    print("--- Performing Career Trajectory Analysis ---")
    
    system_message = """
    You are an experienced career counselor. Analyze the career progression
    and suggest logical next roles based on the current trajectory, skills,
    and experience level.
    """
    
    human_prompt = f"""
    Resume Data:
    {json.dumps(resume_data, indent=2)}
    
    Analyze the career trajectory and provide:
    1. current_level: current career level (entry, mid, senior, etc.)
    2. logical_next_roles: 3-5 suggested next roles with reasoning
    3. timeline_estimates: estimated time to reach each role
    4. progression_path: suggested career path progression
    5. industry_insights: relevant industry trends affecting career path
    
    Return as JSON object.
    """
    
    return get_structured_json_output(llm, system_message, human_prompt)

def salary_benchmarking(skills, experience_years, location="US"):
    """
    Get salary benchmarking using Adzuna API (free tier)
    Note: You'll need to sign up for Adzuna API key
    """
    print("--- Performing Salary Benchmarking ---")
    
    # This is a mock implementation - you'll need Adzuna API key
    ADZUNA_APP_ID = os.getenv("ADZUNA_APP_ID")
    ADZUNA_APP_KEY = os.getenv("ADZUNA_APP_KEY")
    
    salary_data = {
        "skills": {},
        "market_average": 0,
        "percentile_25": 0,
        "percentile_75": 0,
        "recommendations": []
    }
    
    # Mock implementation - replace with actual API calls
    for skill in skills[:5]:  # Limit to top 5 skills
        salary_data["skills"][skill] = {
            "average_salary": 85000,
            "demand_level": "High" if skill in ["Python", "Cybersecurity"] else "Medium"
        }
    
    return salary_data

def upskilling_recommendations(resume_data, target_roles, llm):
    """
    Generate personalized upskilling recommendations
    """
    print("--- Generating Upskilling Recommendations ---")
    
    system_message = """
    You are a career development expert. Analyze the gap between current 
    skills and target roles to provide specific, actionable upskilling 
    recommendations.
    """
    
    human_prompt = f"""
    Current Resume:
    {json.dumps(resume_data, indent=2)}
    
    Target Roles: {target_roles}
    
    Provide detailed upskilling recommendations including:
    1. skill_gaps: specific skills missing for target roles
    2. learning_paths: recommended courses/certifications
    3. timeline: suggested learning timeline
    4. priority_order: which skills to learn first
    5. resources: free/paid learning resources
    6. project_ideas: practical projects to build skills
    
    Return as JSON object.
    """
    
    return get_structured_json_output(llm, system_message, human_prompt)

if __name__ == "__main__":
    llm = initialize_llm()
    
    if llm:
        # Sample data for testing
        sample_resume_data = {
            "skills": ["Python", "SIEM", "Network Security", "Firewall", "Incident Response"],
            "experience": [
                {
                    "role": "IT Security Intern",
                    "duration": "1 year",
                    "level": "Entry"
                }
            ],
            "education": "BS in Cybersecurity",
            "certifications": ["Security+"]
        }
        
        sample_job_market_data = {
            "high_demand_skills": {
                "Python": 85,
                "Cloud Security": 78,
                "SIEM": 72,
                "Threat Intelligence": 65,
                "Incident Response": 70
            },
            "emerging_skills": {
                "Zero Trust": 45,
                "DevSecOps": 52,
                "AI Security": 38
            }
        }
        
        # Test skills heatmap
        heatmap_analysis = generate_skills_heatmap(sample_resume_data, sample_job_market_data, llm)
        if heatmap_analysis:
            print("Skills Heatmap Analysis:")
            print(json.dumps(heatmap_analysis, indent=2))
        
        # Test career trajectory
        trajectory = career_trajectory_analysis(sample_resume_data, llm)
        if trajectory:
            print("\nCareer Trajectory Analysis:")
            print(json.dumps(trajectory, indent=2))
        
        # Test upskilling recommendations
        target_roles = ["Cybersecurity Analyst", "SOC Analyst", "Security Engineer"]
        upskilling = upskilling_recommendations(sample_resume_data, target_roles, llm)
        if upskilling:
            print("\nUpskilling Recommendations:")
            print(json.dumps(upskilling, indent=2))
        
        # Test salary benchmarking
        salary_data = salary_benchmarking(sample_resume_data["skills"], 1)
        print("\nSalary Benchmarking:")
        print(json.dumps(salary_data, indent=2))