"""Collect the model's own replies to a varied prompt set, for a frequency-ranked draft token list (draft_ids.py
--freq). Runs against a modelator server (server_e2e.ps1 -Client). The prompts avoid the bench fixtures' topics
(the Odyssey, LRU caches, B-trees / LSM trees) and the non-English test chats (the Odyssey; papermaking), so lists
built from these replies are measured on unseen text.

    python freq_corpus.py URL OUT.jsonl [--max-tokens 800]

Each line of OUT.jsonl: {"name", "lang", "temp", "text", "n_tokens"}. Thinking off (as the fixtures); every third
prompt is sampled (T 0.6, top_p 0.95, top_k 20, seed 1), the rest greedy.
"""
import json
import sys
import time
import urllib.request

PROMPTS = [
    # English prose
    ("en", "Write an essay on the causes and consequences of the French Revolution."),
    ("en", "Write a short story about a lighthouse keeper who finds a message in a bottle."),
    ("en", "Write a persuasive op-ed arguing that cities should invest more in public libraries."),
    ("en", "Describe the life cycle of a star, from nebula to white dwarf, neutron star or black hole."),
    ("en", "Write a heartfelt letter from a grandmother to her grandson who is leaving for university."),
    ("en", "Summarize the history of the printing press and its effect on European society."),
    ("en", "Write a travel guide for three days in Kyoto, with places to eat and a daily schedule."),
    ("en", "Write a product description and a launch announcement for a solar-powered camping lantern."),
    ("en", "Write a poem about autumn rain in a city, then explain the imagery you used."),
    ("en", "Write a biography of Marie Curie for a high-school audience."),
    ("en", "Discuss the ethical questions raised by self-driving cars."),
    ("en", "Write a review of an imaginary science fiction film about first contact with an ocean planet."),
    # English explanations / conversation
    ("en", "Explain how TCP congestion control works, including slow start and fast retransmit."),
    ("en", "How do mRNA vaccines train the immune system? Explain step by step."),
    ("en", "Explain the attention mechanism in transformer neural networks with a small numeric example."),
    ("en", "What is ownership and borrowing in Rust? Give examples of common compiler errors and fixes."),
    ("en", "Explain what inflation is, what causes it, and how central banks try to control it."),
    ("en", "How does GPS determine your position? Include the role of relativity."),
    ("en", "I keep procrastinating on my thesis. Can you give me a practical plan for the next two weeks?"),
    ("en", "Compare renting and buying a home for a young family, with the main financial trade-offs."),
    ("en", "Explain how a compiler turns source code into machine code, stage by stage."),
    ("en", "What are the differences between HTTP/1.1, HTTP/2 and HTTP/3?"),
    # code
    ("code", "Write a Python script that downloads a CSV file from a URL, cleans missing values with pandas and "
             "plots monthly averages with matplotlib."),
    ("code", "Write a React component in TypeScript for a searchable, paginated table of users, with hooks."),
    ("code", "Implement a thread-safe bounded queue in C++17 with condition variables, and a small test."),
    ("code", "Write a Go HTTP server with JSON endpoints for creating, listing and deleting notes, using only the "
             "standard library."),
    ("code", "Write a Rust command-line tool that counts word frequencies in a text file and prints the top 20."),
    ("code", "Write SQL to create tables for a library system (books, members, loans) and five useful queries."),
    ("code", "Write a Bash script that backs up a directory to a dated tar.gz archive and deletes archives older "
             "than 30 days."),
    ("code", "Write an HTML page with CSS for a responsive pricing table with three plans."),
    ("code", "Implement Dijkstra's shortest path algorithm in Java with a priority queue, with comments."),
    ("code", "Write a Node.js Express middleware that rate-limits requests per IP, with Jest tests."),
    ("code", "Write a Python asyncio web scraper that fetches 50 pages concurrently with a semaphore and retries."),
    ("code", "Write a Dockerfile and a docker-compose.yml for a Flask app with PostgreSQL and Redis."),
    ("code", "Refactor this function to be more readable and explain the changes:\n\ndef f(a):\n    r=[]\n    for i in "
             "range(len(a)):\n        if a[i]%2==0 and a[i]>10 or a[i]<0:\n            r.append(a[i]*2)\n    return r"),
    ("code", "Write a Python class for a 2D matrix with addition, multiplication, transpose and determinant, plus "
             "unittest tests."),
    # structured
    ("struct", "Output a JSON object describing 15 fictional employees with name, age, department, skills (list) "
               "and manager id. No prose."),
    ("struct", "Make a markdown table comparing 10 programming languages by typing, speed, main use and year."),
    ("struct", "Write a YAML configuration for a Kubernetes deployment with 3 replicas, a service and an ingress."),
    ("struct", "Output 40 lines of CSV with columns date, city, temperature_c, humidity, rainfall_mm. No prose."),
    # math / reasoning
    ("math", "Prove that the square root of 2 is irrational, then prove there are infinitely many primes."),
    ("math", "A train leaves at 9:40 at 72 km/h and another at 10:15 at 90 km/h on the same track. When does the "
             "second catch up? Show the steps."),
    ("math", "Explain eigenvalues and eigenvectors with a worked 2x2 example in LaTeX."),
    ("math", "Solve the integral of x^2 e^x dx by parts, and check the result by differentiation."),
    # other languages
    ("zh", "请写一篇关于长城的文章，介绍它的修建历史、结构特点和今天的意义。"),
    ("zh", "请解释一下机器学习中的过拟合是什么，以及如何避免过拟合。"),
    ("zh", "我下个月要去成都旅游五天，请帮我安排一个详细的行程，包括美食推荐。"),
    ("ja", "日本の四季の行事について、それぞれの季節ごとに詳しく説明してください。"),
    ("ja", "プログラミング初心者に向けて、Pythonを学ぶための一か月の学習計画を作ってください。"),
    ("ko", "한국의 전통 음식인 김치의 역사와 종류, 만드는 방법을 설명해 주세요."),
    ("ko", "효과적인 시간 관리 방법에 대해 대학생을 위한 조언을 써 주세요."),
    ("ru", "Напишите эссе о влиянии Пушкина на русскую литературу."),
    ("ru", "Объясните, как работает блокчейн, простыми словами и с примерами."),
    ("es", "Escribe un ensayo sobre la importancia de la biodiversidad en la selva amazónica."),
    ("fr", "Explique les causes de la Première Guerre mondiale de manière claire et détaillée."),
    ("de", "Schreibe eine ausführliche Anleitung, wie man einen Gemüsegarten auf dem Balkon anlegt."),
    ("pt", "Escreva um artigo sobre os benefícios da atividade física para a saúde mental."),
    ("it", "Descrivi la storia del Rinascimento italiano e i suoi artisti principali."),
    ("ar", "اكتب مقالاً عن أهمية القراءة في حياة الإنسان وفوائدها."),
    ("hi", "भारत के स्वतंत्रता संग्राम के बारे में एक निबंध लिखिए।"),
    ("vi", "Hãy viết một bài luận về tầm quan trọng của giáo dục đối với sự phát triển của đất nước."),
    ("th", "เขียนบทความเกี่ยวกับประวัติศาสตร์และวัฒนธรรมของประเทศไทย"),
    ("tr", "Yapay zekânın eğitimdeki rolü hakkında bir makale yazın."),
    ("pl", "Napisz esej o znaczeniu ochrony środowiska w XXI wieku."),
]


def chat(url, text, max_tokens, temp):
    body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "temperature": temp,
            "reasoning_effort": "off", "chat_template_kwargs": {"enable_thinking": False}}
    if temp > 0:
        body.update(top_p=0.95, top_k=20, seed=1)
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        print(__doc__)
        return 2
    url, out = a[0].rstrip("/"), a[1]
    mt = int(a[a.index("--max-tokens") + 1]) if "--max-tokens" in a else 800
    t0, total = time.time(), 0
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for i, (lang, text) in enumerate(PROMPTS):
            temp = 0.6 if i % 3 == 2 else 0.0
            r = chat(url, text, mt, temp)
            reply = r["choices"][0]["message"]["content"]
            n = r.get("usage", {}).get("completion_tokens", 0)
            total += n
            f.write(json.dumps({"name": f"p{i:02d}", "lang": lang, "temp": temp, "text": reply, "n_tokens": n},
                               ensure_ascii=False) + "\n")
            f.flush()
            print(f"p{i:02d} {lang:6s} T{temp} {n:5d} tokens  {time.time() - t0:7.1f} s")
    print(f"{len(PROMPTS)} replies, {total} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
