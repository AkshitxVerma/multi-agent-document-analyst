# Information Security Policy

Owner: Security Office (CISO). Version 3.0, effective 15 January 2026.

## Data classification

Helios Freight classifies data into four levels: Public, Internal, Confidential and Restricted. Customer shipment manifests and pricing contracts are Confidential. Payment card data, employee health records and authentication secrets are Restricted.

Restricted data must be encrypted at rest with customer-managed keys in Cloud KMS and may only be stored in approved systems listed in the data register.

## Passwords and authentication

Passwords must be at least 14 characters long. Multi-factor authentication (MFA) is mandatory for all employee accounts; hardware security keys are required for administrators and for anyone with production access. Passwords must not be reused across systems, and a password manager (Keyhold) is provided to every employee.

## Access reviews

Managers must review their team's access to Confidential and Restricted systems every quarter. Access for leavers must be revoked within 4 hours of their departure being confirmed by HR.

## Laptops and devices

Company laptops must have full-disk encryption enabled and must lock automatically after 5 minutes of inactivity. Personal devices may access email and chat only through the managed mobile app and may never store Restricted data.

## Phishing and reporting

Suspected phishing emails must be reported with the "Report Phish" button or forwarded to phish@helios-freight.example. Any suspected security incident must be reported to the Security Operations Center (SOC) within 1 hour of discovery, via the #sec-incidents channel or the SOC hotline.

## Security training

All employees must complete security awareness training within 30 days of joining and annually thereafter. Engineers must additionally complete secure coding training every year.

## Exceptions

Exceptions to this policy require a written risk acceptance signed by the CISO and are valid for a maximum of 6 months.
