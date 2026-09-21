FROM node:18-alpine

WORKDIR /app

# Copy dependency specifications
COPY package.json package-lock.json ./
RUN npm install

# Copy frontend source files
COPY . .

# Build production bundle
RUN npm run build

# Install lightweight static server
RUN npm install -g serve

EXPOSE 3000

# Serve static dashboard on port 3000
CMD ["serve", "-s", "dist", "-l", "3000"]
