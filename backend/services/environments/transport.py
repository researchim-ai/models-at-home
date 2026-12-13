"""HTTP policy shared by text and numeric environments, without numerical imports."""
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError("Environment redirects are not supported; enter the final base URL")
