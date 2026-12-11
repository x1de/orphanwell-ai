FROM node:22-slim AS build
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci
COPY . .
ARG VITE_API_URL=http://localhost:8000
ENV VITE_API_URL=$VITE_API_URL
RUN npm run build

FROM nginx:1.29-alpine
# nginx's mime.types has no .mjs entry, so MapLibre's worker module is served as
# application/octet-stream and the browser refuses it (blank map).
RUN sed -i 's/ js;/ js mjs;/' /etc/nginx/mime.types
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
