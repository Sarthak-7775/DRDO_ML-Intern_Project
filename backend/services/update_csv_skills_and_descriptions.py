# --- USAGE EXAMPLES ---

# For member dataset:
# update_csv("old_member_dataset_raw.csv", "member_dataset_raw.csv", is_member=True)

# For candidate dataset:
# update_csv("old_candidate_dataset_raw.csv", "candidate_dataset_raw.csv", is_member=False)



import pandas as pd
import random
import csv

# --- Department Skill Dictionaries (as in your code, but you can expand further) ---
department_skills_expanded = {
    "Computer Science": [
        "Python", "Java", "C++", "Machine Learning", "Deep Learning", "Computer Vision",
        "Cybersecurity", "Cloud Computing", "Distributed Systems", "Database Management",
        "Data Structures", "Algorithms", "DevOps", "Software Architecture", "Artificial Intelligence",
        "Big Data", "Software Engineering", "Natural Language Processing", "Blockchain", "Edge Computing",
        "Quantum Computing", "Web Development", "Mobile App Development", "Agile Methodologies",
        "Data Mining", "Data Visualization", "API Design"
    ],
    "Civil Engineering": [
        "AutoCAD", "STAAD Pro", "Structural Analysis", "Project Management", "Surveying",
        "Construction Planning", "Geotechnical Engineering", "Concrete Technology",
        "Building Information Modeling", "Environmental Engineering", "Hydrology",
        "Construction Management", "Transportation Engineering", "Urban Planning",
        "Water Resource Engineering", "Steel Structures", "Earthquake Engineering",
        "Soil Mechanics", "Highway Engineering"
    ],
    "Mechanical Engineering": [
        "CAD", "MATLAB", "Thermodynamics", "SolidWorks", "Fluid Mechanics", "Heat Transfer",
        "Finite Element Analysis", "Automation", "Manufacturing Processes", "Mechatronics",
        "Kinematics", "Material Science", "CAD/CAM", "Robotics", "Dynamics", "Control Systems",
        "HVAC", "3D Printing", "Product Design", "Vibration Analysis"
    ],
    "Electrical Engineering": [
        "Circuit Design", "MATLAB", "Embedded Systems", "Power Systems", "Control Systems",
        "Signal Processing", "PLC Programming", "Electrical Machines", "Smart Grid Technologies",
        "Energy Systems", "High Voltage Engineering", "Renewable Energy", "Smart Grids",
        "Power Electronics", "Instrumentation", "Electrical Safety", "Microgrids", "Electric Vehicles"
    ],
    "Electronics": [
        "VLSI Design", "Digital Communication", "Signal Processing", "PCB Design", "Embedded Systems",
        "Microcontrollers", "Wireless Networks", "Network Protocols", "Antenna Design", "RF Engineering",
        "IoT Systems", "IoT", "Communication Systems", "Microprocessors", "Digital Electronics",
        "VLSI", "FPGA Design", "ASIC Design", "Sensor Networks", "Analog Electronics", "Nanoelectronics"
    ]
}

dept_mapping = {
    "CSE": "Computer Science",
    "CIVIL": "Civil Engineering",
    "MECH": "Mechanical Engineering",
    "ELEC": "Electrical Engineering",
    "ECE": "Electronics"
}

# --- Description Templates ---
member_templates = [
    "{name} brings {years_exp} years of extensive experience specializing in {primary}. Their expertise encompasses {secondary} with demonstrated proficiency in {dept}. As a {designation}, they have led research initiatives, contributed to industry practices, and mentored students.",
    "With {years_exp} years in {dept}, {name} is recognized for {primary} and advanced knowledge in {secondary}. As a {designation}, they have shaped curriculum, guided research, and driven academic excellence.",
    "{name} has {years_exp} years of experience in {dept}, focusing on {primary}. Their technical strengths extend to {secondary}. As a {designation}, they have contributed to innovation and student success.",
    "Over {years_exp} years, {name} has developed expertise in {primary} and {secondary}. As a {designation} in {dept}, they are known for research, teaching, and collaboration.",
    "{name} is a {designation} with {years_exp} years in {dept}. Core strengths: {primary}; also adept in {secondary}. Known for excellence in teaching and research."
]

candidate_templates = [
    "{name} is a {job_level} candidate with {years_exp} years in {dept}. Skilled in {primary}, with working knowledge of {secondary}. Holds a {qualification} degree.",
    "With {years_exp} years of experience, {name} specializes in {primary} and is proficient in {secondary}. As a {qualification} graduate, they are ready for new challenges.",
    "{name} brings {years_exp} years of hands-on experience in {dept}, focusing on {primary}. Their {qualification} background and {job_level} experience make them a valuable asset.",
    "A {job_level} {dept} candidate, {name} has {years_exp} years of experience in {primary} and {secondary}.",
    "{name} is an experienced {job_level} in {dept} with {years_exp} years of industry exposure. Core skills: {primary}, supported by {secondary}."
]

def get_department(dept_code_or_name):
    """Map department code or return as is if already a name."""
    return dept_mapping.get(dept_code_or_name, dept_code_or_name)

def random_skills(dept, min_skills=3, max_skills=7):
    """Randomly select skills for the given department."""
    skills = department_skills_expanded.get(dept, department_skills_expanded["Computer Science"])
    num_skills = random.randint(min_skills, max_skills)
    return random.sample(skills, min(num_skills, len(skills)))

def update_member_row(row):
    dept = get_department(row.get("Branch", row.get("Department", "")))
    name = row["Name"]
    years_exp = row.get("Years_of_Experience", row.get("Years_Of_Work_Experience", ""))
    designation = row.get("Designation", row.get("Current_Profession", ""))
    skills = random_skills(dept)
    primary = ", ".join(skills[:2])
    secondary = ", ".join(skills[2:4]) if len(skills) > 3 else ", ".join(skills[2:])
    template = random.choice(member_templates)
    description = template.format(
        name=name, years_exp=years_exp, dept=dept, designation=designation,
        primary=primary, secondary=secondary
    )
    row["Expertise_Areas"] = ", ".join(skills)
    row["Work_Experience_Description"] = description
    return row

def update_candidate_row(row):
    dept = get_department(row.get("Department_Applied", row.get("Department", "")))
    name = row["Name"]
    years_exp = row.get("Years_Of_Work_Experience", row.get("Years_of_Experience", ""))
    qualification = row.get("Highgest_Education_Qualification", row.get("Highest_Qualification", ""))
    job_level = row.get("Job_Level_Applied", "Junior")
    skills = random_skills(dept)
    primary = ", ".join(skills[:2])
    secondary = ", ".join(skills[2:4]) if len(skills) > 3 else ", ".join(skills[2:])
    template = random.choice(candidate_templates)
    description = template.format(
        name=name, years_exp=years_exp, dept=dept, qualification=qualification,
        job_level=job_level, primary=primary, secondary=secondary
    )
    row["Skills"] = ", ".join(skills)
    row["Work_Education_and_Skill_Description"] = description
    return row

def update_csv(input_file, output_file, is_member=True):
    df = pd.read_csv(input_file)
    updated_rows = []
    for _, row in df.iterrows():
        row = row.to_dict()
        if is_member:
            updated = update_member_row(row)
        else:
            updated = update_candidate_row(row)
        updated_rows.append(updated)
    updated_df = pd.DataFrame(updated_rows)
    updated_df.to_csv(output_file, index=False)
    print(f"✅ Updated CSV saved to {output_file}")


def main():
    print("🚀 Starting CSV Dataset Enhancement...")
    print("=" * 50)
    
    # Update member dataset
    print("\n📊 Updating Member Dataset...")
    update_csv("../../data/raw/old_member_dataset_raw.csv", "../../data/processed/member_dataset_raw.csv", is_member=True)
    
    # Update candidate dataset  
    print("\n👥 Updating Candidate Dataset...")
    update_csv("../../data/raw/old_candidate_dataset_raw.csv", "../../data/processed/candidate_dataset_raw.csv", is_member=False)
    

if __name__ == "__main__":
    main()