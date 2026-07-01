"""
All constants here trace back to explicit language in job_description.md.
Keep it that way -- every rule should be defensible by pointing at a sentence
in the JD, not a vibe. This is what you'll be asked to justify at Stage 5.
"""

# JD: "People who have only worked at consulting firms (TCS, Infosys, Wipro,
# Accenture, Cognizant, Capgemini, etc.) in their entire career."
CONSULTING_FIRMS = {
    "tcs", "tata consultancy services", "infosys", "wipro", "accenture",
    "cognizant", "capgemini", "hcl", "hcltech", "tech mahindra", "mindtree",
    "mphasis", "l&t infotech", "ltimindtree", "genpact", "ibm services",
}

# JD ideal-candidate locations
PREFERRED_CITIES = {"pune", "noida"}
ACCEPTABLE_CITIES = {"hyderabad", "mumbai", "delhi", "delhi ncr", "gurugram", "gurgaon", "bengaluru", "bangalore"}

# JD: "Deep technical depth in modern ML systems -- embeddings, retrieval,
# ranking, LLMs, fine-tuning." + "Things you absolutely need"
RETRIEVAL_KEYWORDS = {
    "embedding", "embeddings", "retrieval", "sentence-transformers",
    "sentence transformers", "openai embeddings", "bge", "e5 embedding",
    "dense retrieval", "semantic search", "vector search",
}
VECTOR_DB_KEYWORDS = {
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch",
    "elasticsearch", "faiss", "vector database", "vector db",
}
EVAL_FRAMEWORK_KEYWORDS = {
    "ndcg", "mrr", "map", "a/b test", "ab test", "offline eval",
    "online eval", "evaluation framework", "precision@", "recall@",
}
RANKING_SYSTEM_KEYWORDS = {
    "ranking system", "search system", "recommendation system",
    "recommender system", "matching system", "ranking model",
    "search infrastructure", "retrieval system",
}
PRODUCTION_SCALE_KEYWORDS = {
    "production", "shipped", "scale", "millions of", "real users",
    "live traffic", "deployed",
}

# Nice-to-have, small bonus weight only
FINE_TUNE_KEYWORDS = {"lora", "qlora", "peft", "fine-tuning", "fine-tune", "finetuning"}
LEARNING_TO_RANK_KEYWORDS = {"learning to rank", "learning-to-rank", "ltr", "xgboost ranking", "neural ranking"}
HR_TECH_KEYWORDS = {"hr-tech", "hr tech", "recruiting", "recruitment", "marketplace", "job platform", "ats"}
DISTRIBUTED_KEYWORDS = {"distributed systems", "large-scale inference", "inference optimization", "sharding", "distributed training"}

# JD: "primary expertise is computer vision, speech, or robotics without
# significant NLP/IR exposure"
CV_SPEECH_ROBOTICS_KEYWORDS = {
    "computer vision", "image classification", "object detection",
    "speech recognition", "asr", "robotics", "slam", "autonomous",
    "image segmentation", "opencv",
}
NLP_IR_KEYWORDS = {
    "nlp", "natural language", "information retrieval", "text",
    "search", "ranking", "language model", "tokeniz", "embedding",
}

# JD: "your 'AI experience' consists primarily of recent (under 12 months)
# projects using LangChain to call OpenAI"
LANGCHAIN_TUTORIAL_KEYWORDS = {"langchain", "llamaindex", "openai api", "chatgpt wrapper", "prompt engineering"}
PRE_LLM_ML_KEYWORDS = {
    "recommendation", "search", "ranking", "retrieval", "nlp",
    "machine learning", "ml pipeline", "feature engineering",
    "click-through", "ctr prediction",
}

# JD: senior/architect titles that raise the "not writing code anymore" flag
NON_CODING_SENIOR_TITLES = {
    "architect", "director", "vp", "vice president", "head of",
    "engineering manager", "chief", "cto",
}

# JD: pure-research signal
RESEARCH_ONLY_TITLES = {"research scientist", "postdoc", "post-doctoral", "phd researcher", "research fellow"}
RESEARCH_ONLY_INDUSTRIES = {"academia", "research", "higher education"}

# Well-known company founding years, used for a cheap honeypot sanity check.
# Deliberately small and conservative -- only flag when we're confident.
KNOWN_COMPANY_FOUNDING_YEAR = {
    "openai": 2015,
    "anthropic": 2021,
    "redrob": 2020,  # fictional platform itself, adjust if bundle says otherwise
    "deepmind": 2010,
    "stability ai": 2020,
    "mistral": 2023,
    "perplexity": 2022,
    "cohere": 2019,
    "hugging face": 2016,
    "weaviate": 2018,
    "pinecone": 2019,
    "qdrant": 2021,
}

TIER5_KEYWORD_SKILLS = {
    "rag", "retrieval augmented generation", "pinecone", "llm", "gpt",
    "vector database", "embeddings", "prompt engineering", "langchain",
    "fine-tuning", "transformer", "generative ai",
}
NON_TECHNICAL_TITLE_MARKERS = {
    "hr", "human resources", "marketing", "content writer", "content",
    "sales", "recruiter", "talent acquisition", "business development",
    "account manager", "customer success", "operations manager",
}
