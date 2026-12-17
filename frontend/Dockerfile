FROM nginx:1.27-alpine

# The nginx image runs envsubst on /etc/nginx/templates/*.template at startup.
ENV BACKEND_URL=http://backend:8000
COPY templates/ /etc/nginx/templates/
COPY index.html /usr/share/nginx/html/
COPY css/ /usr/share/nginx/html/css/
COPY js/ /usr/share/nginx/html/js/

EXPOSE 80
