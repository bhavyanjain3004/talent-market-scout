"""Configuration, country rules, city maps, skill aliases, and thresholds."""

from pathlib import Path
from typing import Literal, TypedDict

CountryCode = Literal["in", "us", "gb"]


class CountryConfig(TypedDict):
    """Formatting and API settings for a supported country."""

    code: CountryCode
    name: str
    currency: str
    salary_unit: str
    divisor: float
    symbol: str
    default_location: str


DEFAULT_COUNTRY: CountryCode = "in"

COUNTRY_CONFIGS: dict[CountryCode, CountryConfig] = {
    "in": {
        "code": "in",
        "name": "India",
        "currency": "INR",
        "salary_unit": "₹ LPA",
        "divisor": 100_000.0,
        "symbol": "₹",
        "default_location": "India",
    },
    "us": {
        "code": "us",
        "name": "United States",
        "currency": "USD",
        "salary_unit": "$k/yr",
        "divisor": 1_000.0,
        "symbol": "$",
        "default_location": "United States",
    },
    "gb": {
        "code": "gb",
        "name": "United Kingdom",
        "currency": "GBP",
        "salary_unit": "£k/yr",
        "divisor": 1_000.0,
        "symbol": "£",
        "default_location": "United Kingdom",
    },
}

COUNTRY_ALIASES: dict[str, CountryCode] = {
    "india": "in",
    "usa": "us",
    "united states": "us",
    "america": "us",
    "gb": "gb",
    "uk": "gb",
    "united kingdom": "gb",
    "britain": "gb",
    "england": "gb",
}

CITY_TO_COUNTRY: dict[str, CountryCode] = {
    # India
    "bangalore": "in",
    "bengaluru": "in",
    "mumbai": "in",
    "delhi": "in",
    "new delhi": "in",
    "ncr": "in",
    "hyderabad": "in",
    "pune": "in",
    "chennai": "in",
    "kolkata": "in",
    "ahmedabad": "in",
    "gurgaon": "in",
    "gurugram": "in",
    "noida": "in",
    "kochi": "in",
    "jaipur": "in",
    # United States
    "texas": "us",
    "austin": "us",
    "dallas": "us",
    "houston": "us",
    "california": "us",
    "san francisco": "us",
    "bay area": "us",
    "los angeles": "us",
    "san diego": "us",
    "new york": "us",
    "nyc": "us",
    "seattle": "us",
    "chicago": "us",
    "boston": "us",
    "atlanta": "us",
    "denver": "us",
    "miami": "us",
    "washington": "us",
    "florida": "us",
    # United Kingdom
    "london": "gb",
    "edinburgh": "gb",
    "glasgow": "gb",
    "leeds": "gb",
    "bristol": "gb",
    "liverpool": "gb",
    "sheffield": "gb",
    "cardiff": "gb",
    "belfast": "gb",
    "scotland": "gb",
}

AMBIGUOUS_CITIES: dict[str, list[str]] = {
    "manchester": ["Manchester, UK (gb)", "Manchester, NH, USA (us)"],
    "springfield": [
        "Springfield, IL, USA (us)",
        "Springfield, MA, USA (us)",
        "Springfield, MO, USA (us)",
    ],
    "birmingham": ["Birmingham, UK (gb)", "Birmingham, AL, USA (us)"],
    "cambridge": ["Cambridge, UK (gb)", "Cambridge, MA, USA (us)"],
    "richmond": ["Richmond, VA, USA (us)", "Richmond, London, UK (gb)"],
}

UNSUPPORTED_LOCATIONS: dict[str, str] = {
    "berlin": "Germany",
    "germany": "Germany",
    "munich": "Germany",
    "dubai": "UAE",
    "uae": "UAE",
    "abu dhabi": "UAE",
    "paris": "France",
    "france": "France",
    "toronto": "Canada",
    "vancouver": "Canada",
    "canada": "Canada",
    "sydney": "Australia",
    "melbourne": "Australia",
    "australia": "Australia",
    "singapore": "Singapore",
    "tokyo": "Japan",
    "japan": "Japan",
    "amsterdam": "Netherlands",
    "netherlands": "Netherlands",
}

GENERIC_ROLES: dict[str, list[str]] = {
    "engineer": ["Software Engineer", "Civil Engineer", "Mechanical Engineer"],
    "developer": ["Backend Developer", "Frontend Developer", "Full Stack Developer"],
    "analyst": ["Data Analyst", "Business Analyst", "Financial Analyst"],
    "manager": ["Product Manager", "Engineering Manager", "Project Manager"],
    "designer": ["Product Designer", "UX Designer", "Graphic Designer"],
    "consultant": ["Management Consultant", "IT Consultant", "HR Consultant"],
}

VAGUE_ANSWERS: frozenset[str] = frozenset(
    {
        "",
        "idk",
        "any",
        "anything",
        "not sure",
        "whatever",
        "no preference",
        "all",
        "n/a",
        "none",
        "skip",
    }
)

SKILL_ALIASES: dict[str, str] = {
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "java": "Java",
    "go": "Go",
    "golang": "Go",
    "c++": "C++",
    "cpp": "C++",
    "rust": "Rust",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "sql": "SQL",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mongodb": "MongoDB",
    "redis": "Redis",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "azure": "Azure",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "docker": "Docker",
    "linux": "Linux",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "snowflake": "Snowflake",
    "databricks": "Databricks",
    "airflow": "Airflow",
    "dbt": "dbt",
    "kafka": "Kafka",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "tableau": "Tableau",
    "excel": "Excel",
    "ms excel": "Excel",
    "spark": "Apache Spark",
    "pyspark": "Apache Spark",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "git": "Git",
}

BROADEN_STEPS: tuple[tuple[str, str], ...] = (
    ("expand_titles", "Expand title variants"),
    ("widen_scope", "Widen location and date window"),
)

ROLE_EXPANSIONS: dict[str, list[str]] = {
    "nurse": ["Registered Nurse", "Staff Nurse", "Clinical Nurse"],
    "engineer": ["Software Engineer", "Systems Engineer", "Platform Engineer"],
    "software engineer": ["Software Developer", "Backend Engineer"],
    "data analyst": ["Business Intelligence Analyst", "Reporting Analyst"],
    "ux designer": ["Product Designer", "UI/UX Designer"],
    "analyst": ["Data Analyst", "Business Analyst", "Operations Analyst"],
    "developer": ["Software Developer", "Backend Developer", "Full Stack Developer"],
    "manager": ["Product Manager", "Project Manager", "Operations Manager"],
    "designer": ["Product Designer", "UX Designer", "UI Designer"],
}

# API, paging, and threshold constants
RESULTS_PER_PAGE = 50
DEFAULT_TARGET_COUNT = 250
DEFAULT_MAX_DAYS_OLD = 30
MIN_VALID_POSTINGS = 25
MIN_BRIEF_POSTINGS = 5
MAX_RETRIES = 2
MAX_CLARIFY_ROUNDS = 2
MAX_SESSION_RUNS = 5
SKILL_CHUNK_SIZE = 40
SKILL_MAX_CONCURRENCY = 2
CACHE_TTL_SECONDS = 86_400

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_ROOT / "data" / "cache"

COUNT_CONFIDENCE_RULES: tuple[tuple[int, Literal["High", "Medium", "Low"]], ...] = (
    (25, "High"),
    (10, "Medium"),
    (0, "Low"),
)
IQR_SPREAD_RATIO_LIMIT = 0.75

OUTLOOK_RULES: tuple[tuple[int, Literal["Favourable", "Competitive", "Hard to fill"], str], ...] = (
    (150, "Hard to fill", "Demand-side proxy: high listing volume across employers."),
    (40, "Competitive", "Demand-side proxy: active hiring across employers; pay band matters."),
    (0, "Favourable", "Demand-side proxy: manageable employer competition relative to volume."),
)
