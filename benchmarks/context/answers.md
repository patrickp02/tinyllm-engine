# Same prompts, three runs

TinyLLM uses W8/A8. Both llama.cpp runs use Q8_0. Matched uses 48-token batches and independent caches. Original uses the previous pooled cache and batch limits. Each block shows the text before the first stop token. A reply marked **limit** reached the 96-token cap.

## 1. How are you today?

**TinyLLM**

~~~text
I'm having a bit of a bad day. I'm feeling a bit overwhelmed and stressed out.
~~~

**llama.cpp matched**

~~~text
I'm doing well. I'm 25 years old. I'm a new mom. I'm feeling a bit overwhelmed.
~~~

**llama.cpp original**

~~~text
I'm doing well. I'm 25 years old. I'm a new mom. I'm feeling a bit overwhelmed.
~~~

## 2. What color is a ripe banana?

**TinyLLM** (limit)

~~~text
The ripe banana is a juicy, sweet, and slightly sweet fruit that's often referred to as a "banana" or "banana fruit." It's a type of fruit that's typically yellow, orange, or red in color, and it's a good source of vitamins A and C, potassium, and fiber.

The ripe banana is typically about 1-2 inches in diameter, and it's a juicy, sweet, and slightly sweet fruit that's often
~~~

**llama.cpp matched**

~~~text
The ripe banana is a juicy, sweet, and slightly sweet fruit that's a popular snack or dessert. It's typically a yellow or orange color, with a slightly sweet and slightly sour taste.
~~~

**llama.cpp original**

~~~text
The ripe banana is a juicy, sweet, and slightly sweet fruit that's a popular snack or dessert. It's typically a yellow or orange color, with a slightly sweet and slightly sour taste.
~~~

## 3. Give me three ways to keep a houseplant healthy.

**TinyLLM** (limit)

~~~text
Here are three ways to keep a houseplant healthy:

1. **Watering**: Water your plant when the top 2-3 inches of soil feel dry to the touch. Overwatering can be fatal, so make sure to check the soil moisture before watering.
2. **Fertilization**: Feed your plant with a balanced, water-soluble fertilizer during the growing season (spring and summer). Dilute the fertilizer to half the recommended strength to avoid burning the roots
~~~

**llama.cpp matched** (limit)

~~~text
Here are three ways to keep a houseplant healthy:

1. **Watering**: Water your houseplant when the top 2-3 inches of soil feel dry to the touch. Overwatering is the most common cause of death in houseplants. Check the soil daily, and water when the top inch of soil feels dry to the touch.
2. **Fertilization**: Feed your houseplant with a balanced, water-soluble fertilizer during the growing season (spring
~~~

**llama.cpp original** (limit)

~~~text
Here are three ways to keep a houseplant healthy:

1. **Watering**: Water your houseplant when the top 2-3 inches of soil feel dry to the touch. Overwatering is the most common cause of death in houseplants. Check the soil daily, and water when the top inch of soil feels dry to the touch.
2. **Fertilization**: Feed your houseplant with a balanced, water-soluble fertilizer during the growing season (spring
~~~

## 4. Explain why the sky is blue in simple words.

**TinyLLM** (limit)

~~~text
The sky is indeed blue because of a process called Rayleigh scattering, which is a natural phenomenon that occurs when sunlight interacts with the Earth's atmosphere. Here's how it works:

When sunlight reaches the Earth's atmosphere, it is mixed with various gases, including nitrogen (N2), oxygen (O2), and other trace gases. These gases scatter short-wavelength light, such as blue and violet light, more than longer-wavelength light, like red and
~~~

**llama.cpp matched** (limit)

~~~text
The sky is indeed blue! It's because of a process called Rayleigh scattering, which occurs when sunlight interacts with the Earth's atmosphere. Here's how it works:

**What is Rayleigh scattering?**

Rayleigh scattering is a phenomenon where light is scattered by tiny particles in the air, such as dust, pollen, and sea salt. These particles scatter light in all directions, making the sky appear blue.

**How does it work?**


~~~

**llama.cpp original** (limit)

~~~text
The sky is indeed blue! It's because of a process called Rayleigh scattering, which occurs when sunlight interacts with the Earth's atmosphere. Here's how it works:

**What is Rayleigh scattering?**

Rayleigh scattering is a phenomenon where light is scattered by tiny particles in the air, such as dust, pollen, and sea salt. These particles scatter light in all directions, making the sky appear blue.

**How does it work?**


~~~

## 5. Write a short story about a dog named Milo.

**TinyLLM** (limit)

~~~text
Milo was a golden retriever with a fluffy coat and a wagging tail that never stopped. He lived with his human family in a cozy little house on the outskirts of town, surrounded by rolling hills and lush green pastures. Milo loved nothing more than playing fetch with his family, chasing after squirrels, and snuggling up on the couch with his owner, a kind old lady named Mrs. Jenkins.

One day, while Milo was out for a
~~~

**llama.cpp matched** (limit)

~~~text
Milo was a golden retriever with a fluffy coat and a wagging tail that never stopped. He lived with his human family in a cozy little house on the outskirts of town, surrounded by rolling hills and lush green forests. Milo loved to play with his family, chasing after balls and toys, and snuggling up on the couch with his owner, a kind old woman named Mrs. Jenkins.

One day, Milo's owner, Mrs. Jenkins
~~~

**llama.cpp original** (limit)

~~~text
Milo was a golden retriever with a fluffy coat and a wagging tail that never stopped. He lived with his human family in a cozy little house on the outskirts of town, surrounded by rolling hills and lush green forests. Milo loved to play with his family, chasing after balls and toys, and snuggling up on the couch with his owner, a kind old woman named Mrs. Jenkins.

One day, Milo's owner, Mrs. Jenkins
~~~

## 6. How do I make scrambled eggs?

**TinyLLM** (limit)

~~~text
The classic scrambled egg! Here's a step-by-step guide to making scrambled eggs:

**Ingredients:**

* 1 large egg
* Salt and pepper to taste
* 1/2 cup unsalted butter or oil
* 1/4 cup heavy cream
* 1/4 cup chopped fresh parsley
* 1/4 cup chopped fresh dill
* 1/4 cup chopped fresh chives
* 1/
~~~

**llama.cpp matched** (limit)

~~~text
The classic scrambled egg! Here's a step-by-step guide to making scrambled eggs:

**Ingredients:**

* 1 large egg
* Salt and pepper to taste
* 1/2 cup unsalted butter or oil
* 1/4 cup heavy cream or whole milk
* 1/4 cup chopped fresh parsley
* 1/4 cup chopped fresh dill
* 1/4 cup chopped fresh chives
*
~~~

**llama.cpp original** (limit)

~~~text
The classic scrambled egg! Here's a step-by-step guide to making scrambled eggs:

**Ingredients:**

* 1 large egg
* Salt and pepper to taste
* 1/2 cup unsalted butter or oil
* 1/4 cup heavy cream or whole milk
* 1/4 cup chopped fresh parsley
* 1/4 cup chopped fresh dill
* 1/4 cup chopped fresh chives
*
~~~

## 7. What is the difference between a river and a lake?

**TinyLLM** (limit)

~~~text
A river and a lake are both forms of water that flow from one place to another, but they have some key differences. Here are the main differences:

**1. Origin**: A river is a natural flow of water that originates from a source, such as a mountain or a body of water. A lake, on the other hand, is a natural body of water that is formed by the deposition of sediment by the action of water.

**2. Flow
~~~

**llama.cpp matched** (limit)

~~~text
The main difference between a river and a lake is their location, size, and type of water.

**River:**

A river is a body of water that flows from one place to another, often through a valley or a gorge. Rivers are characterized by:

1. **Length**: Rivers can be long or short, depending on their size and flow rate.
2. **Depth**: Rivers can be deep or shallow, depending on their depth and the amount
~~~

**llama.cpp original** (limit)

~~~text
The main difference between a river and a lake is their location, size, and type of water.

**River:**

A river is a body of water that flows from one place to another, often through a valley or a gorge. Rivers are characterized by:

1. **Length**: Rivers can be long or short, depending on their size and flow rate.
2. **Depth**: Rivers can be deep or shallow, depending on their depth and the amount
~~~

## 8. Count from one to ten.

**TinyLLM**

~~~text
The answer is 10.
~~~

**llama.cpp matched**

~~~text
The answer is 10.
~~~

**llama.cpp original**

~~~text
The answer is 10.
~~~
