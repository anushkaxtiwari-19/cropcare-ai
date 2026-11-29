export const API_BASE = import.meta.env.VITE_API_BASE || ''

export const guideCards = [
  { name: 'Early blight', crop: 'Tomato · Potato', icon: '◌', accent: 'amber', description: 'A fungal disease associated with Alternaria species. Lower leaves may show brown spots with concentric rings.', steps: ['Improve airflow and avoid overhead irrigation.', 'Remove heavily affected leaves and plant debris.', 'Rotate crops and confirm locally before any treatment.'] },
  { name: 'Late blight', crop: 'Tomato · Potato', icon: '◉', accent: 'rose', description: 'A fast-moving oomycete disease that can spread during cool, wet weather. It needs prompt local attention.', steps: ['Request local extension advice promptly.', 'Avoid handling or composting suspected infected material.', 'Use only locally registered products as advised.'] },
  { name: 'Powdery mildew', crop: 'Many crops', icon: '✳', accent: 'sage', description: 'A common fungal disease that may form pale, powdery patches across leaf surfaces.', steps: ['Increase airflow and avoid overly dense planting.', 'Water the soil rather than wetting the foliage.', 'Monitor new growth and seek a local diagnosis.'] },
  { name: 'Bacterial spot', crop: 'Tomato · Pepper', icon: '◍', accent: 'sky', description: 'Bacterial leaf and fruit spotting can look like other conditions and needs careful local confirmation.', steps: ['Do not handle foliage while it is wet.', 'Sanitize tools between plants and remove debris.', 'Consult a local crop advisor if symptoms spread.'] },
  { name: 'Leaf mold', crop: 'Tomato', icon: '✿', accent: 'sage', description: 'A foliar disease often favored by high humidity and insufficient ventilation.', steps: ['Improve spacing and airflow around plants.', 'Water at soil level when possible.', 'Prune affected foliage using clean tools.'] },
  { name: 'Rust', crop: 'Many crops', icon: '❋', accent: 'amber', description: 'Rust fungi can make orange, brown, or dark pustules, often on the underside of leaves.', steps: ['Scout leaf undersides as well as the upper surface.', 'Remove infected debris and avoid moving it between beds.', 'Ask an agricultural specialist to confirm the cause.'] },
]

export const navigation = [
  { label: 'Home', path: '/', icon: 'home' },
  { label: 'Disease detection', path: '/detect', icon: 'scan' },
  { label: 'Dataset explorer', path: '/datasets', icon: 'dataset' },
  { label: 'Model evaluation', path: '/evaluation', icon: 'chart' },
  { label: 'Disease library', path: '/library', icon: 'book' },
  { label: 'Prediction history', path: '/history', icon: 'history' },
]
