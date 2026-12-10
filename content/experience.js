/*
  EXPERIENCE PAGE (your online CV)
  ------------------------------------------------------------------
  Work, education, awards, skills, certifications and languages.
  Newest entries go first in each list.
*/
window.CONTENT = window.CONTENT || {};

CONTENT.experience = {
  intro:
    "Three years of applied AI and ML engineering, two Master's degrees, and a steady record of peer-reviewed work in Computer Vision and Deep Learning.",

  work: [
    {
      role: "AI/ML Engineer & Project Manager",
      org: "CERTH, Centre for Research & Technology Hellas",
      place: "Thessaloniki, Greece",
      dates: "2023 – Jul 2026",
      summary:
        "Built machine learning and deep learning solutions for computer vision and predictive analytics in EU-funded research projects, from first experiment to integration in real software and hardware.",
      points: [
        "Lead the design, development and deployment of end-to-end ML/DL pipelines for Computer Vision, Machine Learning and predictive analytics, from experimentation to production-ready solutions.",
        "Led a team of four engineers in ML model development, evaluation and optimization, while coordinating overall project management, including planning, partner communication, stakeholder engagement, progress monitoring and alignment of technical activities across international consortium partners.",
        "Developed AI solutions using PyTorch, Hugging Face, YOLO, U-Net variants and Vision Transformers for classification, detection and segmentation tasks.",
        "Explored multimodal LLMs for synthetic annotation generation from UAV thermal imagery, evaluating their impact on downstream object detection performance.",
        "Designed and integrated Python-based REST APIs to expose AI/ML inference capabilities within larger software systems, including mobile applications, platforms and autonomous robotic systems.",
        "Contributed to 15+ scientific publications in Deep Learning.",
      ],
    },
  ],

  education: [
    {
      degree: "MSc in Robotics, STEAM & New Technologies in Education",
      org: "International Hellenic University",
      dates: "2024 – Mar 2026",
      grade: "9.13 / 10",
    },
    {
      degree: "MSc in Artificial Intelligence & Data Analytics",
      org: "University of Macedonia",
      dates: "2022 – 2025",
      grade: "9.19 / 10",
      // Optional: a thesis title, shown as "Thesis: <title>" and linked to url.
      thesis: {
        title: "Post-heuristic cancer segmentation refinement over MRI images and deep learning models",
        url: "https://doi.org/10.3390/ai6090212",
      },
    },
    {
      degree: "BSc in Applied Informatics",
      org: "University of Macedonia",
      dates: "2018 – 2021",
      grade: "7 / 10",
    },
  ],

  awards: [
    {
      title: "Best Paper Award & Editor's Choice",
      by: "MDPI Technologies",
      date: "Jul 2026",
      // Optional: the winning paper, shown as For “<title>” and linked to url.
      paper: {
        title: "Smartphone-Based Citizen Science Tool for Plant Disease and Insect Pest Detection Using Artificial Intelligence",
        url: "https://doi.org/10.3390/technologies12070101",
      },
      url: "https://www.mdpi.com/journal/technologies/awards/3542",
    },
    {
      title: "Best Paper Award",
      by: "IEEE IPAS 2025, Lyon, France",
      date: "Jan 2025",
      paper: {
        title: "AI-based robotic trap for real-time insect detection, monitoring and population prediction",
        url: "https://doi.org/10.1109/IPAS63548.2025.10924486",
      },
      text: "Session “Advances in Image Segmentation for Biological and Agricultural Applications”.",
      url: "https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10924501",
    },
  ],

  skills: [
    { group: "Machine & deep learning", items: ["Python", "PyTorch", "TensorFlow", "scikit-learn", "Hugging Face", "timm", "Ultralytics"] },
    { group: "Computer vision", items: ["Semantic segmentation", "Object detection", "Image classification", "Vision Transformers", "Medical imaging", "Multispectral & thermal imaging", "OpenCV"] },
    { group: "Generative AI & LLMs", items: ["LLM integration", "RAG", "LangChain", "LangGraph", "FAISS", "Embeddings & vector search", "Prompt engineering"] },
    { group: "Agentic AI", items: ["Agentic workflows", "Multi-agent systems", "Tool calling", "Claude Code", "Codex"] },
    { group: "Backend & data", items: ["REST APIs", "FastAPI", "Git", "SQL", "PostgreSQL", "Pandas", "R", "Neo4j"] },
    { group: "ML engineering", items: ["End-to-end pipelines", "Model training", "Data augmentation", "Reproducible research", "Evaluation", "Deployment", "LLM response evaluation"] },
  ],

  certifications: [
    { title: "EASA UAV pilot competency", detail: "A1/A3 and A2" },
  ],

  languages: [
    { name: "Greek", level: "Native" },
    { name: "English", level: "Fluent (C2)" },
    { name: "German", level: "Basic" },
  ],
};
