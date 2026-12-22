import math

# A/B test data
control_users, control_conv = 10000, 500   # 5%
treatment_users, treatment_conv = 10000, 560  # 5.6%

p1 = control_conv / control_users
p2 = treatment_conv / treatment_users
p = (control_conv + treatment_conv) / (control_users + treatment_users)
se = math.sqrt(p * (1-p) * (1/control_users + 1/treatment_users))
z = (p2 - p1) / se

print(f"Control: {p1*100:.2f}%")
print(f"Treatment: {p2*100:.2f}%")
print(f"Lift: {(p2-p1)/p1*100:.1f}%")
print(f"Z-score: {z:.2f}")
print("Significant" if abs(z) > 1.96 else "Not significant")

import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

stats = f"Control {p1*100:.2f}%, Treatment {p2*100:.2f}%, Lift {(p2-p1)/p1*100:.1f}%, Z {z:.2f}, Significant: {abs(z)>1.96}"

response = client.chat.completions.create(
    model="gemini-3.5-flash-lite",
    messages=[
        {"role": "system", "content": "You are experimentation analyst. Give decision in 3 lines: ship or not, why, risk."},
        {"role": "user", "content": stats}
    ],
    temperature=0
)
print("\nDecision:", response.choices[0].message.content)