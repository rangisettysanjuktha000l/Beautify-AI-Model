require('dotenv').config();
const express = require('express');
const cors = require('cors');
const bcrypt = require('bcryptjs');
const crypto = require('crypto');
const nodemailer = require('nodemailer');
const db = require('./db');
const path = require('path');
const fs = require('fs');
const { exec, spawn } = require('child_process');
const multer = require('multer');
const axios = require('axios');
const { v4: uuidv4 } = require('uuid');

const app = express();
const PORT = 3001;

// ── Configuration ─────────────────────────────────────────────────────
const TEMP_DIR = path.join(__dirname, 'temp_images');
const MODEL_DIR = path.join(__dirname, 'model');
const CHECKPOINT_PATH = 'checkpoint/checkpoint_epoch_24.pth';

if (!fs.existsSync(TEMP_DIR)) {
  fs.mkdirSync(TEMP_DIR, { recursive: true });
}

// ── Middleware ────────────────────────────────────────────────────────
app.use(cors({
  origin: ['http://localhost:5173', 'http://localhost:5174', 'http://localhost:3000', 'http://127.0.0.1:3000'],
  credentials: true,
}));
app.use(express.json());

// ── Email Configuration ───────────────────────────────────────────────
const smtpPort = parseInt(process.env.SMTP_PORT || '465');
const transporter = nodemailer.createTransport({
  host: process.env.SMTP_HOST || 'smtp.gmail.com',
  port: smtpPort,
  secure: smtpPort === 465, // Use secure connection for port 465
  auth: {
    user: process.env.SMTP_USER,
    pass: process.env.SMTP_PASS,
  },
});

// Verify SMTP connection on startup
transporter.verify((error) => {
  if (error) {
    console.warn("[BeautifyAI] ⚠️ SMTP connection failed. Reset emails might not be sent.", error.message);
  } else {
    console.log("[BeautifyAI] 📧 SMTP server is ready to take our messages");
  }
});

// Set up multer for image uploads
const upload = multer({ dest: TEMP_DIR });

// ── Helpers ───────────────────────────────────────────────────────────
const _safeRemove = (filePath) => {
  try {
    if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  } catch (err) {
    console.warn(`[BeautifyAI] Could not delete temp file: ${filePath}`, err);
  }
};

const _base64Encode = (filePath) => {
  const bitmap = fs.readFileSync(filePath);
  return Buffer.from(bitmap).toString('base64');
};

const _fallbackResponse = (res, inputPath, message) => {
  try {
    const encoded = _base64Encode(inputPath);
    const ext = path.extname(inputPath).toLowerCase();
    const mimeType = ext === '.png' ? 'image/png' : 'image/jpeg';
    
    _safeRemove(inputPath);
    
    return res.json({
      success: false,
      fallback: true,
      message,
      image_url: `data:${mimeType};base64,${encoded}`,
      status: 'fallback'
    });
  } catch (err) {
    console.error('[BeautifyAI] Fatal error in fallback:', err);
    return res.status(500).json({ success: false, message: 'Critical error serving fallback image.' });
  }
};

// ── Health Check ──────────────────────────────────────────────────────
app.get('/health', (req, res) => {
  const checkpointFull = path.join(MODEL_DIR, CHECKPOINT_PATH);
  const modelExists = fs.existsSync(checkpointFull);
  res.json({ 
    status: 'ok', 
    message: 'BeautifyAI Unified Backend is running ✅',
    model_ready: modelExists,
    port: PORT
  });
});

app.get('/api/health', (req, res) => {
  res.json({ status: 'ok', message: 'BeautifyAI Auth API is running ✅' });
});

// ── AI Inference Endpoint ─────────────────────────────────────────────
app.post('/beautify', upload.single('image'), async (req, res) => {
  console.log(`[BeautifyAI] 📩 Received BEAUTIFY request from ${req.ip}`);
  
  if (!req.file) {
    return res.status(400).json({ success: false, message: 'No image uploaded.' });
  }

  const intensity = req.body.intensity || 0.5;
  const inputPath = req.file.path;
  const outputFileName = `enhanced_${uuidv4()}.jpg`;
  const outputPath = path.join(TEMP_DIR, outputFileName);
  
  console.log(`[BeautifyAI]    Image: ${req.file.originalname}, Intensity: ${intensity}`);

  // Check if model exists
  const checkpointFull = path.join(MODEL_DIR, CHECKPOINT_PATH);
  if (!fs.existsSync(checkpointFull)) {
    console.warn(`[BeautifyAI] ⚠️ Model not found at ${checkpointFull}`);
    return _fallbackResponse(res, inputPath, `Model checkpoint not found at ${CHECKPOINT_PATH}. Showing original.`);
  }

  // EXACT COMMAND: python inference.py -i [input] -o [output] -intensity [val] -w checkpoint/checkpoint_epoch_24.pth
  const cmd = `python inference.py -i "${inputPath}" -o "${outputPath}" -intensity ${intensity} -w "${CHECKPOINT_PATH}"`;
  
  console.log(`[BeautifyAI] 🚀 Launching inference: ${cmd}`);

  exec(cmd, { cwd: MODEL_DIR, timeout: 300000 }, (error, stdout, stderr) => {
    if (error) {
      console.error(`[BeautifyAI] ❌ Inference failed: ${error.message}`);
      console.error(`[BeautifyAI]    stderr: ${stderr}`);
      return _fallbackResponse(res, inputPath, `AI inference failed: ${error.message}`);
    }

    if (!fs.existsSync(outputPath) || fs.statSync(outputPath).size === 0) {
      console.error(`[BeautifyAI] ❌ Output file missing or empty.`);
      return _fallbackResponse(res, inputPath, "AI model failed to generate output.");
    }

    try {
      console.log(`[BeautifyAI] ✅ Inference succeeded. Output: ${outputFileName}`);
      const encoded = _base64Encode(outputPath);
      
      _safeRemove(inputPath);
      _safeRemove(outputPath);

      return res.json({
        success: true,
        fallback: false,
        message: `AI beautification applied at intensity ${intensity}`,
        image_url: `data:image/jpeg;base64,${encoded}`,
        status: 'success'
      });
    } catch (err) {
      console.error(`[BeautifyAI] ❌ Error processing success response: ${err.message}`);
      return _fallbackResponse(res, inputPath, "Error serving enhanced image.");
    }
  });
});

// ── Chat Proxy Endpoint ───────────────────────────────────────────────
app.post('/chat', async (req, res) => {
  console.log(`[BeautifyAI] 📩 Received CHAT request from ${req.ip}`);
  const OLLAMA_URL = "http://localhost:11434/api/chat";
  
  try {
    const response = await axios.post(OLLAMA_URL, req.body, { responseType: 'stream' });
    response.data.pipe(res);
  } catch (err) {
    console.warn("[BeautifyAI] ⚠️ Ollama not reachable or error in chat proxying.");
    res.status(503).json({ error: "Ollama assistant is currently unavailable." });
  }
});

// ── POST /api/signup ──────────────────────────────────────────────────
app.post('/api/signup', async (req, res) => {
  const { name = '', email, password } = req.body;

  // Validation
  if (!email || !email.includes('@')) {
    return res.status(400).json({ success: false, message: 'Please enter a valid email address.' });
  }
  if (!password || password.length < 8) {
    return res.status(400).json({ success: false, message: 'Password must be at least 8 characters.' });
  }

  // Check if email already exists
  const existing = db.prepare('SELECT id FROM users WHERE email = ?').get(email.toLowerCase().trim());
  if (existing) {
    return res.status(409).json({ success: false, message: 'An account with this email already exists.' });
  }

  // Hash the password with bcrypt (12 rounds)
  const password_hash = await bcrypt.hash(password, 12);

  // Insert new user
  const stmt = db.prepare(
    'INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)'
  );
  const result = stmt.run(name.trim(), email.toLowerCase().trim(), password_hash);

  console.log(`✅ New user signed up: ${email}`);

  return res.status(201).json({
    success: true,
    message: 'Account created successfully!',
    user: { id: result.lastInsertRowid, email: email.toLowerCase().trim(), name: name.trim() },
  });
});

// ── POST /api/login ───────────────────────────────────────────────────
app.post('/api/login', async (req, res) => {
  const { email, password } = req.body;

  // Validation
  if (!email || !password) {
    return res.status(400).json({ success: false, message: 'Email and password are required.' });
  }

  // Look up user by email
  const user = db.prepare('SELECT * FROM users WHERE email = ?').get(email.toLowerCase().trim());
  if (!user) {
    console.log(`❌ Login failed – email not found: ${email}`);
    return res.status(401).json({ success: false, message: 'No account found with this email. Please sign up first.' });
  }

  // Compare password against stored hash
  const isMatch = await bcrypt.compare(password, user.password_hash);
  if (!isMatch) {
    console.log(`❌ Login failed – wrong password for: ${email}`);
    return res.status(401).json({ success: false, message: 'Invalid credentials. Please check your password. ❌' });
  }

  console.log(`✅ User logged in: ${email}`);

  return res.json({
    success: true,
    message: 'Login successful!',
    user: { id: user.id, email: user.email, name: user.name },
  });
});

// ── POST /api/forgot-password ─────────────────────────────────────────
app.post('/api/forgot-password', async (req, res) => {
  const { email } = req.body;

  if (!email) {
    return res.status(400).json({ success: false, message: 'Email is required.' });
  }

  // 1. Find user (generic response to avoid enumeration)
  const user = db.prepare('SELECT id FROM users WHERE email = ?').get(email.toLowerCase().trim());
  
  // Even if user doesn't exist, we send success to prevent email leakage
  const successResponse = { success: true, message: 'If an account exists with this email, a reset link has been sent.' };

  if (!user) {
    console.log(`[BeautifyAI] Forgot password request for non-existent email: ${email}`);
    return res.json(successResponse);
  }

  // 2. Generate token
  const token = crypto.randomBytes(32).toString('hex');
  const hashedToken = crypto.createHash('sha256').update(token).digest('hex');
  const expiry = new Date(Date.now() + 3600000).toISOString(); // 1 hour

  // 3. Save to DB
  db.prepare('UPDATE users SET reset_token = ?, reset_token_expiry = ? WHERE id = ?')
    .run(hashedToken, expiry, user.id);

  // 4. Send Email
  const resetLink = `${process.env.FRONTEND_URL || 'http://localhost:3000'}/reset-password/${token}`;
  
  const mailOptions = {
    from: process.env.SMTP_FROM || '"BeautifyAI" <noreply@beautifyai.com>',
    to: email,
    subject: 'Reset Your BeautifyAI Password',
    html: `
      <div style="font-family: sans-serif; max-width: 600px; margin: 0 auto; padding: 20px; border: 1px solid #eee; border-radius: 10px;">
        <h2 style="color: #4f46e5;">BeautifyAI Password Reset</h2>
        <p>You requested a password reset for your account. Please click the button below to set a new password. This link will expire in 1 hour.</p>
        <div style="text-align: center; margin: 30px 0;">
          <a href="${resetLink}" style="background-color: #4f46e5; color: white; padding: 12px 24px; text-decoration: none; border-radius: 8px; font-weight: bold; display: inline-block;">Reset Password</a>
        </div>
        <p>If the button doesn't work, copy and paste this link into your browser:</p>
        <p style="word-break: break-all; color: #666;">${resetLink}</p>
        <hr style="border: 0; border-top: 1px solid #eee; margin: 20px 0;" />
        <p style="font-size: 12px; color: #999;">If you did not request this, you can safely ignore this email.</p>
      </div>
    `,
  };

  try {
    await transporter.sendMail(mailOptions);
    console.log(`[BeautifyAI] Reset email sent to: ${email}`);
    return res.json(successResponse);
  } catch (err) {
    console.error(`[BeautifyAI] ❌ Failed to send reset email to ${email}:`, err);
    // Log the link in dev mode for convenience
    console.log(`[BeautifyAI] Development Reset Link (Fallback): ${resetLink}`);
    
    return res.status(500).json({ 
      success: false, 
      message: 'Failed to send reset email. Please try again later.' 
    });
  }
});

// ── POST /api/reset-password/:token ───────────────────────────────────
app.post('/api/reset-password/:token', async (req, res) => {
  const { token } = req.params;
  const { password } = req.body;

  if (!password || password.length < 8) {
    return res.status(400).json({ success: false, message: 'Password must be at least 8 characters.' });
  }

  // 1. Hash the incoming token to match stored version
  const hashedToken = crypto.createHash('sha256').update(token).digest('hex');

  // 2. Find user with this token and ensure it's not expired
  const user = db.prepare('SELECT id FROM users WHERE reset_token = ? AND reset_token_expiry > ?')
    .get(hashedToken, new Date().toISOString());

  if (!user) {
    return res.status(400).json({ success: false, message: 'Invalid or expired reset token.' });
  }

  // 3. Update password and clear token
  const passwordHash = await bcrypt.hash(password, 12);
  db.prepare('UPDATE users SET password_hash = ?, reset_token = NULL, reset_token_expiry = NULL WHERE id = ?')
    .run(passwordHash, user.id);

  console.log(`[BeautifyAI] Password reset successful for user ID: ${user.id}`);
  
  return res.json({ success: true, message: 'Password has been reset successfully. You can now log in.' });
});

// ── Start Server ──────────────────────────────────────────────────────
app.listen(PORT, () => {
  console.log(`\n🚀 BeautifyAI Backend running at http://localhost:${PORT}`);
  console.log(`   Health check: http://localhost:${PORT}/api/health\n`);
});
