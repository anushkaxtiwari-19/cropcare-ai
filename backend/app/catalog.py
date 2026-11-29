"""Curated, cautious reference copy for common training labels."""
from __future__ import annotations

import re
from typing import Any

REFERENCES: dict[str, dict[str, Any]] = {
    "healthy": {"condition": "Healthy leaf", "description": "No disease pattern was indicated for this class in the training data.", "guidance": ["Continue routine scouting and good irrigation practices.", "Recheck new growth if symptoms appear."], "urgency": "routine"},
    "early blight": {"condition": "Early blight", "description": "A fungal disease associated with Alternaria species; symptoms commonly include lower-leaf spots with concentric rings.", "guidance": ["Avoid overhead watering and remove heavily affected debris.", "Improve air circulation and rotate crops where practical.", "Confirm locally before using any plant-protection product."], "urgency": "monitor"},
    "late blight": {"condition": "Late blight", "description": "A rapidly spreading oomycete disease that can damage foliage and fruit, especially in cool, wet conditions.", "guidance": ["Seek prompt local extension advice; isolate severely affected material.", "Keep foliage dry and do not compost suspected infected plants.", "Use only locally registered products as directed by an agricultural professional."], "urgency": "prompt"},
    "bacterial spot": {"condition": "Bacterial spot", "description": "A bacterial leaf and fruit disease; lesions can be difficult to distinguish from other causes by image alone.", "guidance": ["Avoid handling wet foliage and sanitize tools between plants.", "Remove badly affected debris and ask a local advisor to confirm."], "urgency": "monitor"},
    "leaf mold": {"condition": "Leaf mold", "description": "A foliar fungal disease often favored by humid, poorly ventilated growing conditions.", "guidance": ["Reduce humidity and improve spacing or ventilation.", "Water at soil level and remove affected leaves with clean tools."], "urgency": "monitor"},
    "powdery mildew": {"condition": "Powdery mildew", "description": "A fungal disease that may appear as pale, powdery patches on leaf surfaces.", "guidance": ["Improve air movement and avoid excess nitrogen.", "Remove heavily infected material and verify before treatment."], "urgency": "monitor"},
    "rust": {"condition": "Rust", "description": "Rust fungi may produce orange, brown, or dark pustules, often on leaf undersides.", "guidance": ["Avoid wetting foliage and dispose of infected debris responsibly.", "Consult a local crop advisor if spread continues."], "urgency": "monitor"},
    "fruit rot": {"condition": "Fruit rot", "description": "Rot symptoms can have fungal, bacterial, or environmental causes; this image label alone cannot confirm the pathogen.", "guidance": ["Remove visibly rotting fruit and keep it away from healthy plants.", "Reduce excess moisture and consult local extension for confirmation."], "urgency": "prompt"},
    "bud rot": {"condition": "Bud rot", "description": "Bud or spear decay has several possible causes and warrants prompt in-person assessment.", "guidance": ["Seek advice from a local crop or extension specialist promptly.", "Avoid spreading plant material or applying unverified treatments."], "urgency": "prompt"},
    "yellow leaf": {"condition": "Yellow leaf", "description": "Yellowing can arise from disease, nutrient imbalance, pests, or water stress; visual classification is not diagnostic.", "guidance": ["Check soil moisture, drainage, and recent nutrient management.", "Ask a local advisor to inspect the plant and confirm the cause."], "urgency": "monitor"},
    "ring spot": {"condition": "Ring spot", "description": "Ring-shaped leaf markings have multiple possible causes and should be confirmed locally.", "guidance": ["Avoid moving tools or plant debris between affected and healthy plants.", "Request local extension confirmation before treatment."], "urgency": "monitor"},
}


def describe_class(class_name: str) -> dict[str, Any]:
    normalized = re.sub(r"[_-]+", " ", class_name).strip()
    lower = normalized.lower()
    for key, reference in REFERENCES.items():
        if key in lower:
            return {"class_name": class_name, **reference, "reference_status": "general guidance; verify with local extension"}
    return {
        "class_name": class_name,
        "condition": normalized.title(),
        "description": "This model class comes from the training dataset. An image prediction is not a laboratory diagnosis.",
        "guidance": ["Compare with trusted local crop guidance and consult an agricultural specialist before treatment."],
        "urgency": "review",
        "reference_status": "no class-specific reference guidance available",
    }
