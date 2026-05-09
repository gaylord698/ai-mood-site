from flask import Flask, render_template, request
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import re

app = Flask(__name__)

sentiment_analyzer = pipeline('sentiment-analysis', model='seara/rubert-tiny2-russian-sentiment')

model_name = 'sberbank-ai/rugpt3small_based_on_gpt2'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

def extract_film_title(generated_text: str) -> str:
    if not generated_text:
        return ''
    m = re.search(r'«([^»]{2,100})»', generated_text)
    if m:
        return m.group(1).strip()
    return generated_text.strip().splitlines()[0][:80]

def generate_recommendation(mood):
    prompt = (f'Посоветуй только один популярный фильм для человека, у которого {mood} настроение. '
              'Напиши только название фильма в кавычках «», без описания и комментариев.')
    inputs = tokenizer(prompt, return_tensors='pt')
    outputs = model.generate(
        **inputs,
        max_new_tokens=50,
        do_sample=True,
        top_p=0.9,
        temperature=0.9
    )
    new_tokens = outputs[0][inputs.input_ids.shape[1]:]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return text.strip()

@app.route('/', methods=['GET', 'POST'])
def index():
    recommendation = ''
    user_text = ''

    if request.method == 'POST':
        user_text = request.form.get('user_text', '')

    if user_text:
        result = sentiment_analyzer(user_text)[0]
        label = result['label']

        if label == 'positive':
            mood = 'хорошее'
            recommendation = 'У тебя отличное настроение'
        elif label == 'negative':
            mood = 'плохое'
            recommendation = 'У тебя плохое настроение'
        else:
            mood = 'нейтральное'
            recommendation = 'У тебя нейтральное настроение'
        
        ai_text = extract_film_title(generate_recommendation(mood))
        recommendation = f'Настроение: {mood}. <br>Рекомендация: {ai_text}'
    
    return render_template('index.html', recommendation=recommendation, user_text=user_text)

if __name__ == "__main__":
    app.run(debug=True)