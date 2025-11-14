from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import numpy as np
import os

app = Flask(__name__)

# Load trained model
model = load_model("skin_model_10class_transfer_final.h5")

# Define disease names
disease_names = [
    "Acne",
    "Eczema",
    "Rosacea",
    "Psoriasis",
    "Candidiasis (Fungal Infection)",
    "Benign Keratosis (Non-harmful)",
    "Actinic Keratosis (Pre-cancer patch)",
    "Skin Cancer",
    "Moles (Normal Skin Spot)",
    "Vascular Lesion"
]

# Info dictionary for your UI
disease_info = {
    "Acne": {
        "description": "A common condition causing pimples, blackheads, and oily skin due to clogged pores and hormonal changes.",
        "symptoms": ["Whiteheads", "Blackheads", "Papules", "Pustules", "Cystic pimples", "Oily skin"],
        "causes": ["Hormonal imbalance", "Stress", "Excess sebum production", "Poor skincare habits", "Genetic factors"],
        "treatment": ["Use mild face cleansers", "Apply salicylic acid or benzoyl peroxide creams", "Antibiotics for severe acne", "Avoid heavy makeup"],
        "prevention": ["Keep face clean", "Avoid touching your face often", "Change pillowcases regularly", "Stay hydrated", "Limit oily food"],
        "home_remedies": ["Apply aloe vera gel daily", "Use diluted tea tree oil", "Apply honey and cinnamon masks twice a week"],
        "doctor_advice": "If acne becomes painful or causes scars, consult a dermatologist for stronger medications or laser therapy."
    },
    "Eczema": {
        "description": "A chronic inflammatory skin condition that causes dry, itchy, and cracked skin due to an overactive immune response.",
        "symptoms": ["Severe itching", "Dryness", "Red or dark patches", "Cracked skin", "Blisters"],
        "causes": ["Allergens", "Irritants like soap or detergent", "Dry weather", "Stress", "Genetics"],
        "treatment": ["Use fragrance-free moisturizers", "Apply topical corticosteroids", "Take antihistamines to reduce itching"],
        "prevention": ["Moisturize daily", "Avoid harsh soaps", "Wear soft cotton clothes", "Stay hydrated", "Reduce stress"],
        "home_remedies": ["Apply coconut oil", "Use oatmeal baths", "Aloe vera gel for soothing skin"],
        "doctor_advice": "If eczema leads to infection or severe irritation, visit a dermatologist for prescription-strength creams or oral treatments."
    },
    "Rosacea": {
        "description": "A long-term skin condition that causes facial redness, visible blood vessels, and small red bumps, often triggered by stress or temperature changes.",
        "symptoms": ["Red cheeks and nose", "Visible blood vessels", "Swollen bumps", "Burning sensation"],
        "causes": ["Sunlight exposure", "Alcohol consumption", "Hot drinks", "Spicy foods", "Stress"],
        "treatment": ["Topical antibiotics", "Laser therapy for visible vessels", "Avoid triggers", "Gentle cleansers"],
        "prevention": ["Use sunscreen daily", "Avoid alcohol and caffeine", "Keep skin cool", "Use mild skincare products"],
        "home_remedies": ["Cold compress for redness", "Green tea extract toner", "Aloe vera to calm inflammation"],
        "doctor_advice": "Consult a dermatologist if redness or bumps worsen; prescription creams and laser therapy can help manage symptoms."
    },
    "Psoriasis": {
        "description": "An autoimmune disorder where skin cells build up rapidly, forming scaly, itchy patches commonly on elbows, knees, and scalp.",
        "symptoms": ["Thick red patches", "Flaky white scales", "Itchy or painful skin", "Dry cracked skin that bleeds"],
        "causes": ["Immune system dysfunction", "Genetic factors", "Cold weather", "Stress", "Certain medications"],
        "treatment": ["Topical corticosteroids", "Phototherapy (UV light)", "Vitamin D-based creams", "Oral medications for severe cases"],
        "prevention": ["Keep skin moisturized", "Avoid triggers like alcohol and stress", "Eat anti-inflammatory foods", "Get regular sunlight exposure"],
        "home_remedies": ["Use aloe vera gel", "Apply coconut oil", "Take oatmeal or Epsom salt baths"],
        "doctor_advice": "Consult a dermatologist for long-term management; biologics may be prescribed for chronic cases."
    },
    "Candidiasis (Fungal Infection)": {
        "description": "A yeast infection caused by Candida fungus, leading to itching, redness, and irritation in moist body areas like underarms or groin.",
        "symptoms": ["Red rash", "Itching", "Burning sensation", "White discharge (in severe cases)"],
        "causes": ["Excess moisture", "Poor hygiene", "Weakened immune system", "Tight clothing"],
        "treatment": ["Antifungal creams or powders", "Oral antifungal medications if infection spreads", "Keep area dry and clean"],
        "prevention": ["Avoid tight clothing", "Change sweaty clothes promptly", "Use antifungal powder regularly", "Stay hygienic"],
        "home_remedies": ["Apply diluted apple cider vinegar", "Use coconut oil", "Eat probiotic-rich foods like yogurt"],
        "doctor_advice": "If symptoms persist beyond a week, consult a doctor for proper diagnosis and medication."
    },
    "Benign Keratosis (Non-harmful)": {
        "description": "A harmless, non-cancerous skin growth that appears as brown or black raised spots, commonly in older adults.",
        "symptoms": ["Waxy or scaly texture", "Rough patches", "Mild itching"],
        "causes": ["Aging", "Genetic factors", "Sun exposure"],
        "treatment": ["Usually no treatment needed", "Cryotherapy or laser removal if bothersome"],
        "prevention": ["Use sunscreen regularly", "Avoid tanning beds", "Monitor skin changes"],
        "home_remedies": ["Apply aloe vera or coconut oil for comfort", "Keep area moisturized"],
        "doctor_advice": "If a spot changes color or starts bleeding, consult a dermatologist to rule out cancerous changes."
    },
    "Actinic Keratosis (Pre-cancer patch)": {
        "description": "A scaly or crusty patch on sun-exposed areas that can potentially develop into skin cancer if untreated.",
        "symptoms": ["Rough or dry patches", "Itchiness or tenderness", "Peeling or crusting skin"],
        "causes": ["Chronic sun exposure", "UV damage", "Fair skin type"],
        "treatment": ["Cryotherapy", "Topical medicated creams", "Laser therapy for removal"],
        "prevention": ["Wear sunscreen SPF 30+", "Avoid excessive sun exposure", "Use hats and UV-protective clothing"],
        "home_remedies": ["Apply green tea extract", "Use aloe vera to soothe affected areas"],
        "doctor_advice": "Dermatologist evaluation is needed to confirm if it’s precancerous; early treatment prevents progression."
    },
    "Skin Cancer": {
        "description": "A malignant growth of abnormal skin cells, often caused by UV radiation exposure; can be life-threatening if untreated.",
        "symptoms": ["New or changing moles", "Dark irregular patches", "Bleeding sores that don't heal", "Raised lumps"],
        "causes": ["UV radiation", "Frequent sunburns", "Genetic predisposition"],
        "treatment": ["Surgical removal", "Radiation therapy", "Chemotherapy for advanced stages"],
        "prevention": ["Apply sunscreen daily", "Avoid tanning beds", "Limit direct sun exposure", "Check skin regularly"],
        "home_remedies": ["Use turmeric and aloe vera for minor skin healing (not for treatment)"],
        "doctor_advice": "See a dermatologist immediately if you notice changes in skin color, shape, or bleeding spots — early detection is key."
    },
    "Moles (Normal Skin Spot)": {
        "description": "Small clusters of pigmented cells that appear as brown or black spots, generally harmless and common.",
        "symptoms": ["Flat or raised spot", "Round or oval shape", "Uniform color", "Smooth or slightly rough texture"],
        "causes": ["Genetics", "Sun exposure", "Hormonal changes"],
        "treatment": ["Usually no treatment required", "Can be removed cosmetically if needed"],
        "prevention": ["Avoid prolonged sun exposure", "Apply sunscreen", "Wear hats outdoors"],
        "home_remedies": ["Apply aloe vera for smoothness", "Vitamin E oil to fade pigmentation"],
        "doctor_advice": "If a mole changes color, shape, or size, or starts bleeding — see a dermatologist."
    },
    "Vascular Lesion": {
        "description": "A condition caused by abnormal growth or clustering of blood vessels, visible as red, purple, or blue marks on the skin.",
        "symptoms": ["Red or bluish patches", "Swelling or raised marks", "Occasional discomfort"],
        "causes": ["Genetic factors", "Skin injury", "Age-related changes"],
        "treatment": ["Laser therapy", "Cryotherapy for small lesions", "Sclerotherapy for deeper vessels"],
        "prevention": ["Avoid prolonged sun exposure", "Protect skin from trauma or injury"],
        "home_remedies": ["Apply cold compress for swelling", "Use vitamin C-rich creams for skin strengthening"],
        "doctor_advice": "If lesion grows, bleeds, or becomes painful, consult a dermatologist or vascular specialist."
    }
}



@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # Handle file upload
    file = request.files["file"]
    upload_folder = "static/uploads"
    os.makedirs(upload_folder, exist_ok=True)
    file_path = os.path.join(upload_folder, file.filename)
    file.save(file_path)

    # Preprocess the image
    img = load_img(file_path, target_size=(224, 224))
    img = img_to_array(img) / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = round(float(np.max(prediction)) * 100, 2)

    disease = disease_names[class_index]
    info = disease_info.get(disease, {})

    # Format result for HTML
    result = {
        "name": disease,
        "confidence": confidence,
        "info": info
    }

    return render_template("result.html", result=result, img_filename=file.filename)


if __name__ == "__main__":
    app.run(debug=True)
