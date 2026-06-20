# API Troubleshooting Guide

## API Authentication Errors

### 401 Authentication Failed
**Cause**: Invalid or expired API token
**Solution**: 
1. Generate new token from dashboard
2. Update token in your API client
3. Ensure token is passed in header: `Authorization: Bearer <token>`

### 403 Permission Denied
**Cause**: Token lacks required permissions
**Solution**:
1. Check token permissions in dashboard
2. Add required permissions (read, write, admin)
3. Regenerate token if needed

## Common Error Codes

| Code | Meaning | Solution |
|------|---------|----------|
| 400 | Bad Request | Check request format |
| 401 | Auth Failed | Refresh token |
| 403 | Denied | Check permissions |
| 404 | Not Found | Verify endpoint |
| 500 | Server Error | Contact support |