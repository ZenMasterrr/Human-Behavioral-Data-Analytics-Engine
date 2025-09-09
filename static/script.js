let mediaRecorder;
let audioChunks = [];

function sendText() {
    const input = document.getElementById("user-input").value;
    if (!input) {
        appendMessage("Error", "Please enter some text.");
        return;
    }
    fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: input, is_audio: false })
    })
    .then(response => {
        if (!response.ok) {
            throw new Error(`HTTP error! Status: ${response.status}`);
        }
        return response.json();
    })
    .then(data => {
        if (data.error) {
            appendMessage("Error", data.error);
            return;
        }
        appendMessage("You", input);
        appendMessage("Bot", data.response);
        if (data.redirect) {
            window.open(data.redirect, "_blank");
        }
        playAudio(data.audio_url);
        loadHistory();
    })
    .catch(error => {
        console.error("Error:", error);
        appendMessage("Error", "Failed to communicate with server.");
    });
}

function startRecording() {
    navigator.mediaDevices.getUserMedia({ audio: true })
        .then(stream => {
            mediaRecorder = new MediaRecorder(stream);
            mediaRecorder.ondataavailable = e => audioChunks.push(e.data);
            mediaRecorder.onstop = sendAudio;
            mediaRecorder.start();
        })
        .catch(error => {
            console.error("Error accessing microphone:", error);
            appendMessage("Error", "Failed to access microphone.");
        });
}

function stopRecording() {
    if (mediaRecorder && mediaRecorder.state !== "inactive") {
        mediaRecorder.stop();
    }
}

function sendAudio() {
    if (audioChunks.length === 0) {
        appendMessage("Error", "No audio recorded.");
        return;
    }
    const blob = new Blob(audioChunks, { type: "audio/wav" });
    audioChunks = [];
    const formData = new FormData();
    formData.append("audio", blob, "recording.wav");
    fetch("/chat", {
        method: "POST",
        body: formData
    })
    .then(response => {
        if (!response.ok) {
            throw new Error(`HTTP error! Status: ${response.status}`);
        }
        return response.json();
    })
    .then(data => {
        if (data.error) {
            appendMessage("Error", data.error);
            return;
        }
        appendMessage("You", data.response);
        appendMessage("Bot", data.response);
        if (data.redirect) {
            window.open(data.redirect, "_blank");
        }
        playAudio(data.audio_url);
        loadHistory();
    })
    .catch(error => {
        console.error("Error:", error);
        appendMessage("Error", "Failed to process audio.");
    });
}

function appendMessage(sender, message) {
    const chatBox = document.getElementById("chat-box");
    const div = document.createElement("div");
    div.textContent = `${sender}: ${message}`;
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
}

function playAudio(url) {
    const audio = document.getElementById("audio-player");
    audio.src = url;
    audio.play().catch(error => {
        console.error("Error playing audio:", error);
        appendMessage("Error", "Failed to play audio response.");
    });
}

function loadHistory() {
    fetch("/history")
        .then(response => {
            if (!response.ok) {
                throw new Error(`HTTP error! Status: ${response.status}`);
            }
            return response.json();
        })
        .then(data => {
            const history = document.getElementById("history");
            history.innerHTML = "<h3>Conversation History</h3>";
            data.forEach(item => {
                history.innerHTML += `<p><b>${item.language.toUpperCase()}</b> [${item.timestamp}]: You: ${item.user_input} | Bot: ${item.bot_response}</p>`;
            });
        })
        .catch(error => {
            console.error("Error loading history:", error);
            appendMessage("Error", "Failed to load conversation history.");
        });
}

document.addEventListener("DOMContentLoaded", loadHistory);