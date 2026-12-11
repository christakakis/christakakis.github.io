/*
  SITE-WIDE CONTENT
  ------------------------------------------------------------------
  Edit the text between the quotes. Keep the commas at the end of lines.
  Save the file and refresh the browser to see the change.
  See README.md ("How to update the site") for more help.
*/
window.CONTENT = window.CONTENT || {};

CONTENT.site = {
  name: "Panagiotis Christakakis",
  firstName: "Panagiotis",
  title: "AI / ML Engineer",
  location: "Thessaloniki, Greece",
  // Your email, split in two (name, domain) so spam bots reading the files can't pick it up.
  email: ["panoschristakakis", "gmail.com"],

  links: {
    linkedin: "https://www.linkedin.com/in/christakakis/",
    github: "https://github.com/christakakis",
    scholar: "https://scholar.google.com/citations?user=F3gOMO4AAAAJ&hl=el",
  },

  // Public CV download. Put the PDF in the /cv folder, then set show: true.
  cv: {
    show: true,
    file: "cv/Panagiotis_Christakakis_CV.pdf",
  },

  // Small "open to roles" line under the greeting. Set show: true to display it.
  availability: {
    show: false,
    text: "Open to AI/ML engineering roles",
  },

  // ---------------- Home page: welcome section ----------------
  hero: {
    greeting: "Hi, I'm Panagiotis.",
    headline: "AI/ML engineer based in Thessaloniki, Greece.",
    intro:
      "I design and build AI systems that connect data, models, and software to solve real-world problems. With 3+ years of experience in applied AI engineering, my work spans Computer Vision, Deep Learning, GenAI, LLMs, RAG, and Agentic Systems.",
    photo: "assets/img/hero/panagiotis.webp",
    photoAlt: "Panagiotis Christakakis, smiling, in a maroon TensorFlow T-shirt",
  },

  // Organisations shown in the strip under the welcome section. detail: one line, or a list of lines.
  organisations: [
    { name: "CERTH", detail: "AI/ML Engineer & Project Manager"},
    { name: "University of Macedonia", detail: ["BSc Applied Informatics", "MSc AI & Data Analytics"]},
    { name: "International Hellenic University", detail: "MSc Robotics & STEAM Technologies"},
  ],

  // ---------------- Home page: about ----------------
  about: [
    "My work focuses on the complete AI development lifecycle, from understanding a problem and preparing the data to designing, training, evaluating and integrating machine learning models. I've developed AI solutions across multiple domains, including agriculture, medical imaging, remote sensing and autonomous systems. Beyond hands-on development, I led a team of four engineers and coordinated technical activities within international research consortia.",
    "I see AI as more than model development. Building useful AI systems requires thoughtful experimentation, reliable software, meaningful evaluation and an understanding of the problem being solved. I'm particularly interested in bringing these principles into modern AI applications, including LLMs, retrieval-augmented generation and agentic workflows.",
  ],

  // Short facts next to the about text. Update when they change.
  facts: [
    { value: "3+", label: "Years of experience" },
    { value: "2", label: "Master's degrees" },
    { value: "15+", label: "Publications" },
    { value: "2", label: "Best Paper Awards" },
  ],

  // ---------------- Home page: what I work on ----------------
  expertise: [
    {
      title: "Computer Vision",
      text: "Developing deep learning solutions for object detection, semantic segmentation and image classification across RGB, multispectral, hyperspectral, thermal and medical imagery.",
      tags: ["YOLO", "U-Net", "Vision Transformers", "OpenCV", "CNNs"],
    },
    {
      title: "AI/ML Engineering",
      text: "Designing end-to-end machine learning pipelines covering data preparation, model development, training, evaluation, optimisation and software integration.",
      tags: ["Python", "PyTorch", "TensorFlow", "scikit-learn", "Hugging Face"],
    },
    {
      title: "Generative AI, LLMs & RAG",
      text: "Developing context-aware LLM applications with a focus on retrieval relevance, grounded responses, structured information extraction and answer evaluation.",
      tags: ["OpenAI APIs", "LangChain", "LangGraph", "FAISS", "Embeddings"],
    },
    {
      title: "Agentic AI",
      text: "Hands-on experimentation with AI agents, workflow orchestration, tool calling and AI-assisted software engineering.",
      tags: ["Tool Calling", "Multi-Agent Systems", "Claude Code", "Codex", "Workflow Orchestration"],
    },
    {
      title: "Backend & Integration",
      text: "Integrating AI capabilities into mobile applications, software platforms and autonomous robotic systems through backend services and REST APIs.",
      tags: ["Python", "REST APIs", "FastAPI", "PostgreSQL", "Git", "SQL"],
    },
    {
      title: "Technical leadership",
      text: "Led a team of four engineers and coordinated technical-admin work across international EU-funded consortia.",
      tags: ["Team Leadership", "Project Management", "EU R&D"],
    },
  ],

  // ---------------- Home page: photos slider ----------------
  // Put the picture in assets/img/photos. caption shows under the photo; alt describes it for screen readers.
  // Any shape works: the frame keeps one size, so the page never jumps.
  photos: [
    {
      image: "assets/img/photos/1.webp",
      caption: "Greeks in AI Conference, Serafeio, Athens, Greece, 2025",
      alt: "Panagiotis standing next to his research poster at the Greeks in AI conference",
    },
    {
      image: "assets/img/photos/2.webp",
      caption: "Technical training for EU partners, Famagusta, Cyprus, 2025",
      alt: "Panagiotis pointing at a projected slide during a training session, with an insect trap and a drone on the table",
    },
    {
      image: "assets/img/photos/3.webp",
      caption: "Speaking as MSc Class Valedictorian, University of Macedonia, 2025",
      alt: "Panagiotis in a graduation gown giving a speech at a lectern",
    },
    {
      image: "assets/img/photos/4.webp",
      caption: "Project presentation to the EU consortium, CERTH, Thessaloniki, 2026",
      alt: "Panagiotis at a podium beside a large projected slide about validating AI-based mobile apps",
    },
    {
      image: "assets/img/photos/5.webp",
      caption: "Ageng2024 Conference, Agricultural University of Athens, Greece, 2024",
      alt: "Panagiotis standing next to his research poster at the AgEng 2024 conference",
    },
  ],

  contact: {
    heading: "Let's talk",
    text: "Always open to new ideas, meaningful collaborations and conversations about AI and technology. Feel free to reach out.",
  },
};
