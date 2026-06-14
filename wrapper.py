"""
wrapper.py
Re-export SchoolIRSWrapper để app.py import được.
"""
from school_env import SchoolIRSWrapper, SchoolScenarioGenerator

__all__ = ["SchoolIRSWrapper", "SchoolScenarioGenerator"]
