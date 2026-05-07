import qrcode

url = "http://172.20.10.3:8000"
qr = qrcode.QRCode(version=1, box_size=10, border=5)
qr.add_data(url)
qr.make(fit=True)
img = qr.make_image(fill='black', back_color='white')
img.save('qr_code.png')
print("QR code generated and saved as qr_code.png")