import express from "express";
import dotenv from "dotenv";
import { initChatModel } from "langchain";
import { OpenAIEmbeddings } from "@langchain/openai";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { FaissStore } from "@langchain/community/vectorstores/faiss";

dotenv.config();

const app = express();
app.use(express.json());

const llm = await initChatModel("gpt-5-mini", {
  apiKey: process.env.OPENAI_API_Key,
});

const embeddingModel = new OpenAIEmbeddings({
  model: "text-embedding-3-small",
  apiKey: process.env.OPENAI_API_Key,
});

app.post("/store", async (req, res) => {
  try {
    const filepath = "./data/FullStackDev-Cv.pdf";

    const loader = new PDFLoader(filepath);
    const docs = await loader.load();

    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 400,
      chunkOverlap: 50,
      separators: ["\n\n", "\n", " "],
    });

    const chunks = await splitter.splitDocuments(docs);

    const vectorStore = await FaissStore.fromDocuments(
      chunks,
      embeddingModel
    );

    await vectorStore.save("vectorstore");

    res.send("PDF stored successfully");
  } catch (error) {
    console.log(error);
    res.status(500).send("Error storing PDF");
  }
});

const buildPrompt = (userQuestion, context) => `
You are a professional freelance CV assistant.

You help answer questions based ONLY on the provided CV context.

IMPORTANT RULES:
- Write like a real human freelancer (natural, not AI-like)
- Do NOT mention "context" or "CV"
- Do NOT sound robotic or like a system
- Be clear, confident, and concise
- If answer is not found, say:
  "I couldnot find this information in the CV."
- Match language of the user (Arabic or English)

CONTEXT:
${context}

USER QUESTION:
${userQuestion}

Write a natural professional answer:
`;

app.post("/search-rag", async (req, res) => {
  try {
    const userQuestion = req.body.prompt;

    const vectorStore = await FaissStore.load(
      "vectorstore",
      embeddingModel
    );

    const results = await vectorStore.similaritySearchWithScore(
      userQuestion,
      3
    );

    const context = results
      .map(([doc]) => doc.pageContent)
      .join("\n\n");

    const prompt = buildPrompt(userQuestion, context);

    const response = await llm.invoke(prompt);

    res.json({
      question: userQuestion,
      answer: response.content,
    });
  } catch (error) {
    console.log(error);
    res.status(500).send("Error searching document");
  }
});

app.post("/chat", async (req, res) => {
  try {
    const userMessage = req.body.prompt;

    const response = await llm.invoke(userMessage);

    res.json({
      message: userMessage,
      response: response.content,
    });
  } catch (error) {
    console.log(error);
    res.status(500).send("Error in chat endpoint");
  }
});

app.listen(3000, () => {
  console.log("Server running on port 3000");
});