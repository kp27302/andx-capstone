# Frontend Setup Instructions

## Node.js Installation Required

To run the frontend, you need Node.js installed on your system.

### Install Node.js

1. **Download Node.js**:
   - Visit: https://nodejs.org/
   - Download the LTS (Long Term Support) version
   - For Windows: Download the `.msi` installer

2. **Install Node.js**:
   - Run the installer
   - Follow the installation wizard
   - Make sure to check "Add to PATH" option

3. **Verify Installation**:
   ```bash
   node --version
   npm --version
   ```

### Setup Frontend

Once Node.js is installed:

1. **Navigate to frontend directory**:
   ```bash
   cd crypto-gru-agent/frontend
   ```

2. **Install dependencies**:
   ```bash
   npm install
   ```

3. **Start development server**:
   ```bash
   npm run dev
   ```

4. **Open in browser**:
   - The app will be available at: http://localhost:3000
   - Open this URL in your browser

### Preview Without Node.js

If you can't install Node.js right now, you can view a static preview:

1. **Open the preview file**:
   - Navigate to: `crypto-gru-agent/frontend/preview.html`
   - Open it in any web browser
   - This shows the UI design but without live functionality

### Troubleshooting

**Issue: `npm` command not found**
- Solution: Make sure Node.js is installed and added to PATH
- Restart your terminal/command prompt after installation

**Issue: Port 3000 already in use**
- Solution: Kill the process using port 3000 or use a different port:
  ```bash
  npm run dev -- -p 3001
  ```

**Issue: Dependencies installation fails**
- Solution: Try clearing npm cache:
  ```bash
  npm cache clean --force
  npm install
  ```

### Production Build

To create a production build:

```bash
npm run build
npm start
```

### Environment Variables

Create a `.env.local` file in the frontend directory:

```env
NEXT_PUBLIC_API_URL=http://localhost:8000
```

This tells the frontend where to find the backend API.

