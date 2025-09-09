import os
import base64
import time
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from twilio.rest import Client
from dotenv import load_dotenv

load_dotenv()

SCOPES = ['https://www.googleapis.com/auth/gmail.readonly']

def authenticate_gmail():
    creds = None
    if os.path.exists('token.json'):
        creds = Credentials.from_authorized_user_file('token.json', SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
            creds = flow.run_local_server(port=0)
        with open('token.json', 'w') as token:
            token.write(creds.to_json())
    return build('gmail', 'v1', credentials=creds)


TWILIO_SID = os.getenv('TWILIO_SID')
TWILIO_AUTH_TOKEN = os.getenv('TWILIO_AUTH_TOKEN')
FROM_WHATSAPP = os.getenv('FROM_WHATSAPP')
TO_WHATSAPP = os.getenv('TO_WHATSAPP') 

client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)

def send_whatsapp_alert(subject, snippet):
    message = client.messages.create(
        body=f'New Email:\nSubject: {subject}\n\nSnippet: {snippet}',
        from_=FROM_WHATSAPP,
        to=TO_WHATSAPP
    )
    print(f'Alert sent: {message.sid}')

def monitor_gmail():
    service = authenticate_gmail()
    processed_ids = set()
    while True:
        results = service.users().messages().list(userId='me', labelIds=['INBOX'], maxResults=5).execute()
        messages = results.get('messages', [])
        for msg in messages:
            msg_id = msg['id']
            if msg_id in processed_ids:
                continue
            msg_data = service.users().messages().get(userId='me', id=msg_id, format='full').execute()
            headers = msg_data['payload']['headers']
            subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')
            sender = next((h['value'] for h in headers if h['name'] == 'From'), 'Unknown Sender')
            snippet = msg_data.get('snippet', '')
            if "Passed" in subject.lower() or "pandeyharshit673@gmail.com" in sender.lower():
                send_whatsapp_alert(subject, snippet)
            processed_ids.add(msg_id)
        time.sleep(30) 

if __name__ == "__main__":
    monitor_gmail()