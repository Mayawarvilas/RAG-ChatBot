const API_BASE = "http://127.0.0.1:8000";

const CHAT_URL = `${API_BASE}/generate`;
const UPLOAD_URL = `${API_BASE}/upload-pdf`;

const sendBtn = document.getElementById("send-btn");
const msgInput = document.getElementById("msg-input");
const chatScroll = document.getElementById("chat-scroll");
const fileInput = document.getElementById("file-input");


// ======================
// EVENTS
// ======================

sendBtn.addEventListener(
  "click",
  sendMessage
);

msgInput.addEventListener(
  "keydown",
  function(e){

    if(
      e.key === "Enter" &&
      !e.shiftKey
    ){

      e.preventDefault();

      sendMessage();

    }

  }
);

msgInput.addEventListener(
  "input",
  function(){

    this.style.height = "auto";

    this.style.height =
      Math.min(this.scrollHeight, 160)
      + "px";

    document.getElementById(
      "char-count"
    ).textContent =
      this.value.length;

  }
);

fileInput.addEventListener(
  "change",
  uploadPDF
);


// ======================
// SEND MESSAGE
// ======================

async function sendMessage(){

  const text =
    msgInput.value.trim();

  if(!text){
    return;
  }

  document
    .getElementById("empty-state")
    ?.remove();

  renderMessage(
    "user",
    text
  );

  msgInput.value = "";

  showTyping();

  try{

    const response =
      await fetch(CHAT_URL,{

        method:"POST",

        headers:{
          "Content-Type":"application/json"
        },

        body:JSON.stringify({
          text:text
        })

      });

    const data =
      await response.json();

    await new Promise(resolve =>
      setTimeout(resolve, 1200)
    );

    removeTyping();

    await typeMessage(
      "ai",
      data.answer || "No response"
    );

  }
  catch(error){

    removeTyping();

    renderMessage(
      "ai",
      "Backend connection failed"
    );

    console.error(error);

  }

}


// ======================
// MESSAGE UI
// ======================

function renderMessage(role,text){

  const wrapper =
    document.createElement("div");

  wrapper.className =
    `msg ${role}`;

  wrapper.innerHTML = `
  
    <div class="avatar ${role}">
      ${role === "user" ? "You" : "DQ"}
    </div>

    <div class="msg-body">

      <div class="bubble">

        ${formatMessage(text)}

      </div>

    </div>

  `;

  chatScroll.appendChild(wrapper);

  scrollBottom();

}


function formatMessage(text){

  if(!text){
    return "";
  }

  return String(text)
    .replace(/</g,"&lt;")
    .replace(/>/g,"&gt;")
    .replace(/\n/g,"<br>");

}


// ======================
// TYPEWRITER EFFECT
// ======================

async function typeMessage(role,text){

  const wrapper =
    document.createElement("div");

  wrapper.className =
    `msg ${role}`;

  wrapper.innerHTML = `
  
    <div class="avatar ${role}">
      ${role === "user" ? "You" : "DQ"}
    </div>

    <div class="msg-body">

      <div class="bubble"></div>

    </div>

  `;

  chatScroll.appendChild(wrapper);

  const bubble =
    wrapper.querySelector(".bubble");

  let currentText = "";

  for(let i = 0; i < text.length; i++){

    currentText += text[i];

    bubble.innerHTML =
      formatMessage(currentText);

    scrollBottom();

    await new Promise(resolve =>
      setTimeout(resolve, 10)
    );

  }

}


// ======================
// TYPING
// ======================

function showTyping(){

  const typing =
    document.createElement("div");

  typing.className = "msg ai";

  typing.id = "typing";

  typing.innerHTML = `
  
    <div class="avatar ai">
      DQ
    </div>

    <div class="msg-body">

      <div class="bubble">
        Thinking...
      </div>

    </div>

  `;

  chatScroll.appendChild(typing);

  scrollBottom();

}


function removeTyping(){

  document
    .getElementById("typing")
    ?.remove();

}


// ======================
// FILE UPLOAD
// ======================

function triggerUpload(){

  fileInput.click();

}


async function uploadPDF(event){

  const files =
    event.target.files;

  if(!files.length){
    return;
  }

  for(const file of files){

    const formData =
      new FormData();

    formData.append(
      "file",
      file
    );

    renderMessage(
      "user",
      `Uploading ${file.name}...`
    );

    try{

      const response =
        await fetch(UPLOAD_URL,{

          method:"POST",

          body:formData

        });

      const data =
        await response.json();

      renderMessage(
        "ai",
        data.message ||
        `${file.name} uploaded successfully`
      );

      addUploadedFile(
        file.name
      );

    }
    catch(error){

      renderMessage(
        "ai",
        `Failed to upload ${file.name}`
      );

      console.error(error);

    }

  }

}


// ======================
// FILE LIST
// ======================

function addUploadedFile(filename){

  const container =
    document.getElementById(
      "uploaded-files"
    );

  const item =
    document.createElement("div");

  item.className = "doc-item";

  item.innerHTML = `
  
    <i class="ti ti-file-text"></i>

    <span>${filename}</span>

  `;

  container.appendChild(item);

}


// ======================
// SCROLL
// ======================

function scrollBottom(){

  chatScroll.scrollTop =
    chatScroll.scrollHeight;

}