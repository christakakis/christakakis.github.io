/*
  PROJECTS
  ------------------------------------------------------------------
  Two lists live here:
    1. CONTENT.projects  -> the main project case studies (Projects page; featured ones also on Home)
    2. CONTENT.archive   -> older coursework and side projects, shown as a compact list

  To ADD a project: copy one { ... } block, paste it where you want it in the list,
  and change the text. To REMOVE one: delete its whole { ... }, block.
  Fields you don't need can be deleted or left empty ("" or []); they won't show.

  Fields:
    slug       short unique id, lowercase-with-dashes (used in links: /projects/#slug)
    title      project name
    type       e.g. "Professional R&D", "Academic research", "Personal project"
    year       e.g. "2025" (optional)
    featured   true = also shown on the Home page (keep it to about 4)
    domains    used by the filter buttons on the Projects page
    summary    1-2 sentences shown on the card
    problem    optional, shown inside "Details"
    approach   list of what you did, shown inside "Details"
    results    list of outcomes, shown inside "Details"
    note       optional small print (limitations etc.)
    stack      technology tags
    image      path to an image (svg / webp / jpg / png) e.g. assets/img/pubs/..., or "drawing:rag" for a drawing
    imageAlt   short description of the image for screen readers
    imageCredit optional source line under the card, e.g. for a figure from a paper
    links      list of { label, url }
*/
window.CONTENT = window.CONTENT || {};

CONTENT.projects = [
  {
    slug: "mri-segmentation",
    title: "Brain tumour segmentation with slice-aware refinement",
    type: "UoM",
    year: "2025",
    featured: true,
    domains: ["Medical Imaging"],
    summary:
      "Deep-learning segmentation of lower-grade glioma in MRI scans, plus a post-processing method I designed that uses neighbouring slices to make the predictions more consistent.",
    problem:
      "A 2D network can segment each MRI slice well on its own and still produce tumour regions that jump or vanish between neighbouring slices.",
    approach: [
      "Trained and compared U-Net and Attention U-Net variants on axial FLAIR scans, with different loss and activation functions.",
      "Split the data by patient so that correlated slices never leak between training and test sets.",
      "Designed a post-heuristic refinement step that checks overlap with adjacent slices and prediction confidence, then makes conservative corrections to ambiguous pixels.",
    ],
    results: ["The refinement improved segmentation for about two-thirds of patients."],
    note: "Research work. Not clinically validated.",
    stack: ["Python", "U-Net", "Attention U-Net", "MRI", "Semantic segmentation"],
    image: "assets/img/pubs/mri-segmentation.webp",
    imageAlt: "MRI slices with ground-truth tumour masks and overlays",
    imageCredit: "Figure from Christakakis & Protopapadakis, AI (MDPI), 2025. CC BY 4.0.",
    links: [
      { label: "Read the paper", url: "https://doi.org/10.3390/ai6090212" },
      { label: "Code on GitHub", url: "https://github.com/christakakis/post_heuristic_cancer_segmentation_refinement" },
    ],
  },  
  {
    slug: "uav-thermal-synthetic-data",
    title: "Synthetic training data for drone inspection of solar panels",
    type: "CERTH",
    year: "2025",
    featured: true,
    domains: ["Generative AI", "UAV & Robotics"],
    summary:
      "Using a multimodal LLM to help generate annotated synthetic samples for detecting faults on photovoltaic panels in drone thermal imagery.",
    problem:
      "Fault detection in thermal drone images is held back by how few annotated fault examples exist.",
    approach: [
      "Explored multimodal LLM-assisted generation of fault annotations from thermal images.",
      "Built a cut-and-paste pipeline that places faults onto panels to create new training samples.",
      "Trained YOLOv11 detectors for panels and faults, and compared configurations with and without synthetic data.",
    ],
    results: ["Measured how the synthetic data changed downstream detection performance."],
    stack: ["Python", "Multimodal LLMs", "YOLOv11", "Synthetic data", "Thermal imaging"],
    image: "assets/img/pubs/solar_pvs.webp",
    imageAlt: "Drone thermal image of solar panel rows with hotspots, a crack and dust marked in red",
    links: [{ label: "Read the paper", url: "https://doi.org/10.1109/EEAE65901.2025.11273362" }],
  },
  {
    slug: "citizen-science-app",
    title: "Citizen-science app for plant disease and pest detection",
    type: "CERTH",
    year: "2024",
    featured: true,
    domains: ["Smart Agriculture"],
    summary:
      "A mobile app where growers photograph a leaf or an insect trap and get an AI diagnosis back. I worked on the detection models and on the Python REST API that serves them to the app.",
    approach: [
      "Developed and evaluated CNN-based models for plant disease and insect pest recognition.",
      "Built the Python REST API that connects the models to the mobile app, including input and output handling.",
      "Integrated with the wider system built by the project team: Ionic and Angular app, PostgreSQL, Keycloak and RabbitMQ.",
    ],
    results: [
      "Detection mAP above 70%.",
      "The paper received the Best Paper Award and Editor's Choice from MDPI Technologies.",
    ],
    stack: ["Python", "CNNs", "REST API", "PostgreSQL", "Ionic", "Angular"],
    image: "assets/img/pubs/citizen-science-app.webp",
    imageAlt: "Screenshots of the mobile app showing detected pests on tomato leaves",
    imageCredit: "Figure from Christakakis et al., Technologies (MDPI), 2024. CC BY 4.0.",
    links: [{ label: "Read the paper", url: "https://doi.org/10.3390/technologies12070101" }],
  },
  {
    slug: "document-rag",
    title: "Question answering over PDF documents with RAG",
    type: "Personal Project",
    year: "",
    featured: true,
    domains: ["Generative AI"],
    summary:
      "A Streamlit app that answers questions about PDF invoices by retrieving the relevant passages first, and extracts exact fields such as invoice numbers with deterministic rules instead of letting the model guess.",
    problem:
      "General-purpose LLMs can guess or reword exact values in documents. Retrieval gives the model the source text; deterministic extraction keeps structured fields exact.",
    approach: [
      "Extracted PDF text with PyMuPDF, keeping page metadata.",
      "Split documents into overlapping chunks, embedded them, and indexed them in FAISS.",
      "Built a LangGraph workflow: retrieve the most relevant chunks, then generate an answer instructed to use only that evidence.",
      "Showed the retrieved context in the interface so every answer can be checked.",
    ],
    results: ["Tested on sample documents, checking retrieval relevance and answer correctness by hand."],
    stack: ["Python", "PyMuPDF", "LangChain", "LangGraph", "OpenAI API", "FAISS", "Streamlit"],
    image: "drawing:rag",
    imageAlt: "Diagram of a document flowing through retrieval into an answer",
    links: [{ label: "Code on GitHub", url: "https://github.com/christakakis/invoice-rag" }],
  },  
  {
    slug: "insect-monitoring",
    title: "Insect detection and population forecasting in greenhouses",
    type: "CERTH",
    year: "2025",
    featured: false,
    domains: ["Smart Agriculture", "UAV & Robotics"],
    summary:
      "Counting pests on sticky-trap photos with object detection, then forecasting insect populations from those counts to support earlier decisions in the greenhouse.",
    approach: [
      "Built detection datasets from greenhouse glue-trap images for pests such as whiteflies and aphids.",
      "Evaluated several detector architectures, mostly from the YOLO family.",
      "Explored time-series models, including ARIMAX, to forecast pest populations.",
    ],
    stack: ["Python", "YOLO", "Object detection", "Time-series forecasting", "ARIMAX"],
    image: "assets/img/pubs/insect-traps.webp",
    imageAlt: "Yellow sticky traps with detected insects marked in red",
    imageCredit: "Figure from Kapetas et al., AgriEngineering (MDPI), 2025. CC BY 4.0.",
    links: [
      { label: "Read the paper", url: "https://doi.org/10.3390/agriengineering7020029" },
      { label: "Robotic trap paper", url: "https://doi.org/10.1109/IPAS63548.2025.10924486" },
    ],
  },
  {
    slug: "botrytis-vision-transformers",
    title: "Early plant disease detection with Vision Transformers",
    type: "CERTH",
    year: "2024",
    featured: false,
    domains: ["Smart Agriculture"],
    summary:
      "Detecting grey mould (Botrytis cinerea) on plants from multispectral images, including infections not yet visible to the eye, with Vision Transformer backbones and a custom augmentation method.",
    approach: [
      "Compared CNN and Vision Transformer backbones, including MobileViT combined with U-Net++ for segmentation.",
      "Designed a cut-and-paste augmentation that adds examples of rare infected regions to counter class imbalance.",
      "Used multispectral images (visible and near-infrared bands) with ImageNet-pretrained weights for transfer learning.",
    ],
    results: ["The custom augmentation improved results by more than 10%."],
    stack: ["PyTorch", "timm", "Vision Transformers", "MobileViT", "U-Net++", "Multispectral imaging"],
    image: "assets/img/pubs/botrytis-vit.webp",
    imageAlt: "Multispectral plant images next to segmentation masks of healthy and infected leaves",
    imageCredit: "Figure from Christakakis et al., AI (MDPI), 2024. CC BY 4.0.",
    links: [
      { label: "Read the paper", url: "https://doi.org/10.3390/ai5030063" },
      { label: "Related paper", url: "https://doi.org/10.1016/j.atech.2024.100580" },
    ],
  },
];

/*
  ARCHIVE: older coursework and side projects.
  Each group has a title and a list of items { title, text, url }.
*/
CONTENT.archive = [
  {
    group: "Machine learning",
    items: [
      { title: "Image classification with Bag of Visual Words", text: "Mammal image classification using the BoVW technique.", url: "https://github.com/christakakis/machine_learning/tree/main/(2)%20Classification%20(Computer%20Vision%20-%20BoVW)" },
      { title: "Sequence-to-sequence chatbot", text: "A simple chatbot trained on Microsoft's MetaLWOz dataset.", url: "https://github.com/christakakis/chatbot" },
      { title: "Image clustering", text: "Deep learning models combined with clustering on Fashion-MNIST.", url: "https://github.com/christakakis/machine_learning/tree/main/(4)%20Unsupervised%20Learning%20(Clustering)" },
      { title: "Bankruptcy classification", text: "Comparing models on financial indicators to classify businesses.", url: "https://github.com/christakakis/machine_learning/tree/main/(1)%20Classification%20(Supervised%20Learning)" },
      { title: "NLTK sentence generator and review classifier", text: "Bigram and trigram text generation; sentiment classification of movie reviews.", url: "https://github.com/christakakis/machine_learning/tree/main/(5)%20NLTK%20Library%20%E2%80%93%20Sentence%20Generator%20%26%20Classify%20Reviews" },
      { title: "CNN architectures on CIFAR-10", text: "Comparing convolutional architectures and loss functions.", url: "https://github.com/christakakis/machine_learning/tree/main/(3)%20CNN%20Architecture" },
      { title: "SmokersCollabFilter", text: "Item-item collaborative filtering recommender, built from data collected at our family kiosk.", url: "https://github.com/christakakis/SmokersCollabFilter" },
    ],
  },
  {
    group: "Data analysis with R",
    items: [
      { title: "Tidying the WHO dataset", text: "Basic R functions to reshape data into tidy format.", url: "https://github.com/christakakis/r_data_analysis/tree/main/(1)%20Simple%20R%20functions" },
      { title: "Plots with ggplot2", text: "Faceted scatter plots, box plots and histograms on Queen songs and Big Mac prices.", url: "https://github.com/christakakis/r_data_analysis/tree/main/(2)%20Simple%20R%20plots%20with%20ggplot2" },
      { title: "Rules, correction and imputation", text: "Cleaning the dirty_iris dataset with editrules, deducorrect and VIM.", url: "https://github.com/christakakis/r_data_analysis/tree/main/(3)%20Rules%2C%20Correcting%2C%20Imputing%20with%20R" },
      { title: "Olympic Games results", text: "Univariate, multivariate and time-series analysis of track and field results.", url: "https://github.com/christakakis/r_data_analysis/tree/main/(4)%20Visualization%20of%20the%20Olympic%20Games%20with%20R" },
      { title: "Interactive maps", text: "Geographic data with cshapes, leaflet and tmap, with a Shiny dashboard.", url: "https://github.com/christakakis/r_data_analysis/tree/main/(5)%20Interactive%20Maps%20with%20use%20of%20cshapes%2C%20leaflet%20and%20tmap%20(Dashboard%20Included)" },
      { title: "Graphs and shortest paths", text: "Directed graph of capitals and shortest paths, with a Shiny dashboard.", url: "https://github.com/christakakis/r_data_analysis/tree/main/(6)%20Graph%20plots%20and%20shortest%20paths%20(Dashboard%20Included)" },
      { title: "Music albums dashboard", text: "Interactive visualisations of albums, genres and artists.", url: "https://github.com/christakakis/r_data_analysis/tree/main/(7)%20Interesting%20interactive%20visualizations%20(Dashboard%20Included)" },
      { title: "NYPD shooting incidents", text: "Exploratory visualisations across several NYC datasets.", url: "https://github.com/christakakis/r_data_analysis/tree/main/(8)%20Visualizations%20of%20NYPD%20shooting%20incidents%20(Dashboard%20Included)" },
    ],
  },
  {
    group: "Graph and network analysis",
    items: [
      { title: "Network measurements", text: "Comparing real and synthetic social networks.", url: "https://github.com/christakakis/graph_network_analysis/tree/main/productionAndNetworkMeasurements" },
      { title: "Community detection", text: "Comparing community detection algorithms on the polblogs network.", url: "https://github.com/christakakis/graph_network_analysis/tree/main/communityDetectionTechniques" },
      { title: "Node embeddings", text: "Node2Vec embeddings evaluated on link prediction and clustering.", url: "https://github.com/christakakis/graph_network_analysis/tree/main/node2VecClusteringLinkPrediction" },
      { title: "Cypher queries in Neo4j", text: "Data model and queries for an online lending library.", url: "https://github.com/christakakis/cypher_neo4j_queries" },
      { title: "Data centre traffic analysis", text: "Traffic characteristics extracted from a PCAP trace.", url: "https://github.com/christakakis/trace_pcap_analysis" },
      { title: "Flow migration with OpenFlow", text: "Moving a network flow to another path and measuring delay, loss and reordering.", url: "https://github.com/christakakis/open-flow_migration/" },
    ],
  },
  {
    group: "Computational optimisation",
    items: [
      { title: "Sparse matrix formats", text: "Compressed Sparse Row and Column representations.", url: "https://github.com/christakakis/computational_optimization" },
      { title: "Scaling techniques", text: "Equilibration and arithmetic-mean scaling for linear programs.", url: "https://github.com/christakakis/computational_optimization" },
      { title: "Presolve: eliminating k-ton constraints", text: "Reducing linear programs and detecting infeasibility.", url: "https://github.com/christakakis/computational_optimization" },
      { title: "Exterior point simplex-type algorithm", text: "An implementation of the exterior point algorithm.", url: "https://github.com/christakakis/computational_optimization" },
      { title: "TSP parser and solvers", text: "Parser for TSPLIB instances, Lin-Kernighan-Helsgaun tours and CVRP routes.", url: "https://github.com/christakakis/computational_optimization" },
    ],
  },
];
