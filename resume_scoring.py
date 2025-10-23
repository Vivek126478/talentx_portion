import os
import json
import re
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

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

def calculate_keyword_match_score(resume_text, job_description):
    """
    Calculate keyword matching score using TF-IDF and cosine similarity
    """
    print("--- Calculating Keyword Match Score ---")
    
    # Combine texts for vectorization
    documents = [resume_text, job_description]
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    
    try:
        tfidf_matrix = vectorizer.fit_transform(documents)
        
        # Calculate cosine similarity
        similarity_matrix = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])
        keyword_score = similarity_matrix[0][0] * 100
        
        # Get matching keywords
        feature_names = vectorizer.get_feature_names_out()
        resume_vector = tfidf_matrix[0].toarray()[0]
        job_vector = tfidf_matrix[1].toarray()[0]
        
        # Find important keywords from job description
        important_keywords = []
        for i, weight in enumerate(job_vector):
            if weight > 0.1:  # Threshold for important keywords
                important_keywords.append(feature_names[i])
        
        # Check which important keywords are in resume
        resume_keywords = []
        for i, weight in enumerate(resume_vector):
            if weight > 0 and feature_names[i] in important_keywords:
                resume_keywords.append(feature_names[i])
        
        missing_keywords = [kw for kw in important_keywords if kw not in resume_keywords]
        
        return {
            "keyword_match_score": round(keyword_score, 2),
            "matched_keywords": resume_keywords,
            "missing_keywords": missing_keywords,
            "total_important_keywords": len(important_keywords),
            "match_percentage": round((len(resume_keywords) / len(important_keywords)) * 100, 2) if important_keywords else 0
        }
    
    except Exception as e:
        print(f"Error calculating keyword match: {e}")
        return {"keyword_match_score": 0, "matched_keywords": [], "missing_keywords": []}

def calculate_quantified_achievements_score(bullet_points, llm):
    """
    Calculate percentage of quantified achievements in resume
    """
    print("--- Calculating Quantified Achievements Score ---")
    
    system_message = """
    You are a resume analysis expert. Analyze bullet points and identify
    which ones contain quantified achievements (numbers, percentages, metrics).
    Return only JSON with the analysis.
    """
    
    human_prompt = f"""
    Analyze these resume bullet points and identify which contain quantified achievements:
    {json.dumps(bullet_points, indent=2)}
    
    Return JSON with:
    - total_bullet_points: total number of bullet points
    - quantified_bullet_points: list of bullet points with quantifications
    - non_quantified_bullet_points: list of bullet points without quantifications
    - quantification_percentage: percentage of bullet points that are quantified
    - suggestions: suggestions for adding quantification to non-quantified points
    """
    
    analysis = get_structured_json_output(llm, system_message, human_prompt)
    
    if analysis:
        # Calculate score based on quantification percentage
        quant_percentage = analysis.get('quantification_percentage', 0)
        quant_score = min(quant_percentage, 100)  # Cap at 100
        
        analysis['quantified_achievements_score'] = round(quant_score, 2)
    
    return analysis

def calculate_skills_relevance_score(resume_skills, job_requirements, llm):
    """
    Calculate skills relevance score between resume and job requirements
    """
    print("--- Calculating Skills Relevance Score ---")
    
    system_message = """
    You are a skills matching expert. Compare resume skills with job requirements
    and calculate a relevance score. Identify skill gaps and strengths.
    """
    
    human_prompt = f"""
    Resume Skills: {json.dumps(resume_skills, indent=2)}
    
    Job Requirements: {json.dumps(job_requirements, indent=2)}
    
    Analyze and provide:
    - matched_skills: skills that directly match job requirements
    - transferable_skills: skills that could be relevant with reframing
    - missing_skills: important skills missing from resume
    - skills_relevance_score: percentage score (0-100)
    - gap_analysis: detailed analysis of skill gaps
    - strength_analysis: analysis of strongest matching skills
    
    Return as JSON object.
    """
    
    return get_structured_json_output(llm, system_message, human_prompt)

def generate_ats_optimization_suggestions(resume_data, job_description, llm):
    """
    Generate ATS optimization suggestions for the resume
    """
    print("--- Generating ATS Optimization Suggestions ---")
    
    system_message = """
    You are an ATS (Applicant Tracking System) optimization expert.
    Analyze the resume against the job description and provide specific
    suggestions to improve ATS compatibility and ranking.
    """
    
    human_prompt = f"""
    Resume Data:
    {json.dumps(resume_data, indent=2)}
    
    Job Description:
    {job_description}
    
    Provide ATS optimization suggestions including:
    - keyword_optimization: specific keywords to add
    - section_improvements: how to improve each section
    - formatting_recommendations: ATS-friendly formatting tips
    - content_enhancements: how to better match job requirements
    - ranking_improvements: strategies to improve ATS ranking
    
    Return as JSON object.
    """
    
    return get_structured_json_output(llm, system_message, human_prompt)

def calculate_overall_resume_score(keyword_score, quant_score, skills_score):
    """
    Calculate overall resume score with weighted components
    """
    print("--- Calculating Overall Resume Score ---")
    
    # Weighted scoring (adjust weights as needed)
    weights = {
        'keyword_match': 0.4,      # 40% weight to keyword matching
        'quantified_achievements': 0.3,  # 30% weight to quantified achievements
        'skills_relevance': 0.3     # 30% weight to skills relevance
    }
    
    overall_score = (
        keyword_score * weights['keyword_match'] +
        quant_score * weights['quantified_achievements'] +
        skills_score * weights['skills_relevance']
    )
    
    return {
        "overall_score": round(overall_score, 2),
        "score_breakdown": {
            "keyword_match_score": keyword_score,
            "quantified_achievements_score": quant_score,
            "skills_relevance_score": skills_score
        },
        "weights_applied": weights,
        "grade": get_grade(overall_score)
    }

def get_grade(score):
    """Convert numerical score to letter grade"""
    if score >= 90: return "A+"
    elif score >= 85: return "A"
    elif score >= 80: return "A-"
    elif score >= 75: return "B+"
    elif score >= 70: return "B"
    elif score >= 65: return "B-"
    elif score >= 60: return "C+"
    elif score >= 55: return "C"
    else: return "Needs Improvement"

def perform_complete_resume_analysis(resume_data, job_description, llm):
    """
    Perform complete resume analysis and scoring
    """
    print("=== Performing Complete Resume Analysis ===")
    
    # Extract text for keyword matching
    resume_text = extract_resume_text(resume_data)
    
    # Calculate individual scores
    keyword_analysis = calculate_keyword_match_score(resume_text, job_description)
    quant_analysis = calculate_quantified_achievements_score(
        extract_all_bullet_points(resume_data), llm
    )
    skills_analysis = calculate_skills_relevance_score(
        resume_data.get('skills', []), 
        extract_job_requirements(job_description),
        llm
    )
    
    # Extract scores
    keyword_score = keyword_analysis.get('keyword_match_score', 0)
    quant_score = quant_analysis.get('quantified_achievements_score', 0) if quant_analysis else 0
    skills_score = skills_analysis.get('skills_relevance_score', 0) if skills_analysis else 0
    
    # Calculate overall score
    overall_analysis = calculate_overall_resume_score(keyword_score, quant_score, skills_score)
    
    # Get ATS optimization suggestions
    ats_suggestions = generate_ats_optimization_suggestions(resume_data, job_description, llm)
    
    return {
        "overall_analysis": overall_analysis,
        "keyword_analysis": keyword_analysis,
        "quantification_analysis": quant_analysis,
        "skills_analysis": skills_analysis,
        "ats_optimization_suggestions": ats_suggestions,
        "improvement_recommendations": generate_improvement_recommendations(
            keyword_analysis, quant_analysis, skills_analysis
        )
    }

def extract_resume_text(resume_data):
    """Extract all text from resume data for keyword analysis"""
    text_parts = []
    
    # Add skills
    text_parts.extend(resume_data.get('skills', []))
    
    # Add experience
    for exp in resume_data.get('experience', []):
        text_parts.append(exp.get('role', ''))
        text_parts.append(exp.get('company', ''))
        text_parts.append(exp.get('description', ''))
        text_parts.extend(exp.get('bulletPoints', []))
    
    # Add education
    for edu in resume_data.get('education', []):
        text_parts.append(edu.get('degree', ''))
        text_parts.append(edu.get('institution', ''))
    
    return ' '.join(text_parts)

def extract_all_bullet_points(resume_data):
    """Extract all bullet points from resume"""
    bullet_points = []
    
    for exp in resume_data.get('experience', []):
        bullet_points.extend(exp.get('bulletPoints', []))
    
    return bullet_points

def extract_job_requirements(job_description):
    """Extract key requirements from job description (simplified)"""
    # This would be more sophisticated in production
    requirements = []
    
    # Look for common requirement indicators
    requirement_phrases = [
        "requirements:", "qualifications:", "must have", "should have", 
        "required skills", "looking for", "ideal candidate"
    ]
    
    lines = job_description.split('\n')
    for line in lines:
        if any(phrase in line.lower() for phrase in requirement_phrases):
            requirements.append(line)
    
    return requirements if requirements else [job_description]

def generate_improvement_recommendations(keyword_analysis, quant_analysis, skills_analysis):
    """Generate actionable improvement recommendations"""
    recommendations = []
    
    # Keyword recommendations
    if keyword_analysis.get('match_percentage', 0) < 80:
        recommendations.append({
            "category": "Keywords",
            "priority": "High",
            "suggestion": f"Add missing keywords: {', '.join(keyword_analysis.get('missing_keywords', [])[:5])}",
            "impact": "High"
        })
    
    # Quantification recommendations
    if quant_analysis and quant_analysis.get('quantification_percentage', 0) < 60:
        recommendations.append({
            "category": "Quantification",
            "priority": "High",
            "suggestion": "Add metrics and numbers to bullet points to show impact",
            "impact": "High"
        })
    
    # Skills recommendations
    if skills_analysis and skills_analysis.get('skills_relevance_score', 0) < 70:
        recommendations.append({
            "category": "Skills",
            "priority": "Medium",
            "suggestion": "Highlight transferable skills and consider acquiring missing high-demand skills",
            "impact": "Medium"
        })
    
    return recommendations

if __name__ == "__main__":
    llm = initialize_llm()
    
    if llm:
        # Sample data for testing
        sample_resume_data = {
            "skills": ["Python", "SIEM", "Network Security", "Firewall"],
            "experience": [
                {
                    "role": "IT Security Intern",
                    "company": "Tech Corp",
                    "duration": "1 year",
                    "bulletPoints": [
                        "Monitored network traffic for security incidents",
                        "Reduced false positives by 15% through improved alert tuning",
                        "Participated in incident response exercises",
                        "Documented security procedures and protocols"
                    ]
                }
            ],
            "education": [
                {
                    "degree": "BS in Cybersecurity",
                    "institution": "State University"
                }
            ]
        }
        
        sample_job_description = """
        Junior Cybersecurity Analyst
        We are looking for a Junior Cybersecurity Analyst to join our SOC team.
        
        Requirements:
        - 1-2 years experience in cybersecurity
        - Proficiency with Python for security automation
        - Experience with SIEM tools (Splunk preferred)
        - Knowledge of network security and firewall configuration
        - Understanding of incident response procedures
        - Familiarity with cloud security concepts
        
        Nice to have:
        - Security+ certification
        - Experience with threat intelligence platforms
        """
        
        # Perform complete analysis
        analysis_results = perform_complete_resume_analysis(
            sample_resume_data, sample_job_description, llm
        )
        
        print("\n=== RESUME ANALYSIS RESULTS ===")
        print(json.dumps(analysis_results, indent=2))
        
        # Print summary
        overall = analysis_results['overall_analysis']
        print(f"\n=== SUMMARY ===")
        print(f"Overall Score: {overall['overall_score']}/100 ({overall['grade']})")
        print(f"Keyword Match: {overall['score_breakdown']['keyword_match_score']}/100")
        print(f"Quantified Achievements: {overall['score_breakdown']['quantified_achievements_score']}/100")
        print(f"Skills Relevance: {overall['score_breakdown']['skills_relevance_score']}/100")