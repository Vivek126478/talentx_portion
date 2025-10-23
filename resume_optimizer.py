# I am assuming that i would get the output of the parsed resume in a json format

# I am using langchain_groq for content generation

import os
import json
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = "llama-3.1-8b-instant"

# --- End Configuration ---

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


def parse_job_description(job_text, llm):
    print("--- 1. Parsing Job Description (using LangChain + Groq) ---")
    
    system_message = """
    "You are an expert career coach. When given a resume,  
    extract: skills, experience, education. When given a job  
    posting, identify gaps. Generate 5 resume bullet points  
    that emphasize impact and match ATS keywords."
    """
    # job text should be taken from the feature phase 1 json
    human_prompt = f"""
    Job Description:
    ---
    {job_text}
    ---
    
    Extract the requested information as a JSON object.
    """
    
    return get_structured_json_output(llm, system_message, human_prompt)


def quantify_bullet_point(bullet_point, llm):

    print(f"\n--- 2. Rewriting Bullet Point (using LangChain + Groq): '{bullet_point}' ---")
    
    system_message = """
    You are a professional resume writer. Your job is to take a
    vague resume bullet point and rewrite it to be results-driven
    and quantified using the STAR method (Situation, Task, Action, Result).
    
    Suggest 3 strong alternatives.
    Return *only* a valid JSON object with a single key "suggestions" 
    which contains a list of the 3 rewritten strings.
    """
    # Here also the bullet point should be taken from the feature phase 1 json
    
    human_prompt = f"""
    Original bullet point: "{bullet_point}"
    
    Rewrite this to show impact. Invent reasonable metrics 
    if necessary. Provide 3 alternatives as a JSON list.
    """
    
    return get_structured_json_output(llm, system_message, human_prompt)


if __name__ == "__main__":
    
    llm = initialize_llm()
    
    if llm:
        
        sample_job_description = """
        We are hiring a Junior Cybersecurity Analyst for our SOC team.
        The ideal candidate must have 1-2 years of experience with Python
        and SIEM tools like Splunk. You will be responsible for monitoring
        network traffic, analyzing security alerts, and generating incident reports.
        A strong understanding of firewall rules and intrusion detection systems (IDS)
        is required. Nice to have: experience with Wireshark, C++, or a 
        Security+ certification.
        """
        
        parsed_job_data = parse_job_description(sample_job_description, llm)
        
        if parsed_job_data:
            print("Successfully parsed job data:")
            print(json.dumps(parsed_job_data, indent=2))
            
        
        sample_resume_data = {
            "experience": [
                {
                    "role": "IT Security Intern",
                    "bulletPoints": [
                        "Monitored network traffic.",
                        "Responsible for server patch management.",
                        "Helped with a server migration project."
                    ]
                }
            ]
        }
    
        vague_bullet = sample_resume_data["experience"][0]["bulletPoints"][0]
        
        rewrite_suggestions = quantify_bullet_point(vague_bullet, llm)
        
        if rewrite_suggestions:
            print("Successfully generated rewrites:")
            print(json.dumps(rewrite_suggestions, indent=2))
            