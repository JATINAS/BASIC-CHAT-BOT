const sendButton = document.querySelector(".send");
const userMessage = document.querySelector(".text-input");
const chatMessages = document.querySelector(".chat-messages");

let model;
let vocab = [];
let tags = [];
let responses = {};

// Cargar JSON
async function loadIntents() {
  const res = await fetch("intents.json");
  const data = await res.json();

  data.intents.forEach(intent => {
    tags.push(intent.tag);
    responses[intent.tag] = intent.responses;

    intent.patterns.forEach(pattern => {
      pattern.toLowerCase().split(" ").forEach(word => {
        if (!vocab.includes(word)) vocab.push(word);
      });
    });
  });

  return data;
}

// Texto a vector
function textToVector(text) {
  const words = text.toLowerCase().split(" ");
  return vocab.map(word => words.includes(word) ? 1 : 0);
}

// Entrenar modelo
async function trainModel(data) {
  const trainingX = [];
  const trainingY = [];

  data.intents.forEach((intent, index) => {
    intent.patterns.forEach(pattern => {
      trainingX.push(textToVector(pattern));
      trainingY.push(index);
    });
  });

  const xs = tf.tensor2d(trainingX);
  const ys = tf.oneHot(trainingY, tags.length);

  model = tf.sequential();
  model.add(tf.layers.dense({ inputShape: [vocab.length], units: 8, activation: "relu" }));
  model.add(tf.layers.dense({ units: tags.length, activation: "softmax" }));

  model.compile({
    optimizer: "adam",
    loss: "categoricalCrossentropy",
    metrics: ["accuracy"]
  });

  await model.fit(xs, ys, { epochs: 200 });
  console.log("Modelo entrenado");
}

//-----------------------------------------------

sendButton.addEventListener("click", async () => {
    //console.log(userMessage.value);

    const userChat = document.createElement("p");
    userChat.classList.add("user");
    userChat.innerHTML = userMessage.value;
    chatMessages.append(userChat);

    const input = userMessage.value;
    const vector = tf.tensor2d([textToVector(input)]);
    const prediction = model.predict(vector);
    const index = prediction.argMax(1).dataSync()[0];

    const tag = tags[index];
    const replyList = responses[tag];
    const reply = replyList[Math.floor(Math.random() * replyList.length)];

    const chatBot = document.createElement("p");
    chatBot.classList.add("bot");
    chatBot.innerHTML = reply;
    chatMessages.append(chatBot);

    userMessage.value = "";
});

userMessage.addEventListener("keypress", (e) => {
    if (e.key === "Enter") {
        sendButton.click();
    }
});

// Inicializar
(async () => {
  const data = await loadIntents();
  await trainModel(data);
})();



const close = document.querySelector(".close-button");
const chat = document.querySelector(".chat");

close.addEventListener("click", () => {
    chat.classList.toggle("hide");
})